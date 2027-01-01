"""
Copyright (c) 2025 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

"""
Numerical accuracy tests for CuteDSL Fused MoE NVFP4 on Blackwell and Rubin GPUs.

This test file covers both APIs:
1. Functional API: `cute_dsl_fused_moe`
2. Wrapper API: `CuteDslMoEWrapper`

Tests include:
- Numerical accuracy against reference implementation
- CUDA graph capture and replay
- Auto-tuning integration
- API consistency between functional and wrapper APIs
"""

import gc
import weakref

import pytest
import torch

from flashinfer.cute_dsl.utils import is_cute_dsl_arch_supported

_requires_dsl_arch = pytest.mark.skipif(
    torch.cuda.is_available()
    and not is_cute_dsl_arch_supported(
        *torch.cuda.get_device_capability(0), native_only=True
    ),
    reason="installed CuTe DSL does not support this GPU architecture",
)


from flashinfer.tllm_enums import ActivationType
from flashinfer.fused_moe.cute_dsl.moe_utils import (
    normalize_cute_dsl_moe_activation_type,
    validate_cute_dsl_moe_clamped_relu2_config,
    validate_cute_dsl_moe_situ_config,
)
from flashinfer.cute_dsl import is_cute_dsl_available
from flashinfer.quantization.nvfp4_quantization_utils import (
    NVFP44Over6Config,
    env_flag_enabled,
    resolve_nvfp4_4over6,
)
from flashinfer.utils import get_compute_capability
from tests.moe.test_helpers import cute_dsl_moe_swap_ab_reference as swap_ab_reference
from tests.moe.test_helpers.cute_dsl_moe_swap_ab_reference import (
    assert_cute_dsl_moe_bits,
)
from tests.moe_ep.test_helpers.w4a16_reference import (
    assert_w4a16_bits,
    split_w4a16_reference_from_tensors,
)
from .utils import (
    check_accuracy,
    compute_reference_moe_fp4,
    create_moe_tensors,
)


pytestmark = pytest.mark.usefixtures("observe_swap_ab_mma_plans")


@pytest.fixture(autouse=True)
def _skip_sm107_unimplemented_moe_features(request):
    """Skip parameterizations the SM107 (Rubin) W4A4 MoE kernels do not implement.

    ``fused_moe/cute_dsl/rubin/`` holds a narrower specialisation of the
    Blackwell kernels rather than a port of them: the gather kernel implements
    SwiGLU (including its SiTU variant and a clamp limit) and Relu2 but not
    GeGLU-tanh, and its wrapper has no
    ``a_per_token_scale_ptr``. The wrappers raise ``NotImplementedError`` for
    these cases, which is correct behaviour -- but on Rubin it reports as a
    test failure on every CI sweep, for features the kernels were never built
    to have.

    The decision is made from the parameterization alone, before the test body
    runs. It therefore cannot absorb a genuine regression: anything that fails
    for a different reason still fails. That is the difference from matching an
    exception after the fact, which can silently reclassify a real defect.

    These are tracked as product gaps against the Rubin MoE kernels; remove the
    corresponding branch here when a kernel gains the feature.
    """
    if not torch.cuda.is_available():
        return
    if get_compute_capability(torch.device("cuda")) != (10, 7):
        return

    callspec = getattr(request.node, "callspec", None)
    params = getattr(callspec, "params", {}) or {}

    if params.get("swap_ab"):
        pytest.skip("swap_ab requires Blackwell SM100 or SM103")

    # W4A16 uses the shared Blackwell kernel on SM107, including unfused
    # finalize, GeGLU-tanh, and custom SwiGLU constants.
    if params.get("quant_mode") == "w4a16":
        return

    if params.get("use_per_token_activation"):
        pytest.skip(
            "SM107 gather grouped GEMM has no a_per_token_scale pointer "
            "(11 wrapper pointers vs Blackwell's 12)"
        )

    if params.get("activation_type") == ActivationType.GegluTanh:
        pytest.skip("SM107 gather grouped GEMM does not implement GeGLU-tanh")

    # test_geglu_tanh_accuracy sets the activation in its body rather than via a
    # parameter, so it has to be matched by identity. Match the function exactly
    # rather than by substring: test_geglu_tanh_activation_is_supported shares the
    # prefix but only exercises normalize_cute_dsl_moe_activation_type, touches no
    # kernel, and passes on SM107 -- a substring match silently dropped it.
    if request.node.function.__name__ == "test_geglu_tanh_accuracy":
        pytest.skip("SM107 gather grouped GEMM does not implement GeGLU-tanh")

    # Pins the recipe through the per-token path, which SM107 does not have.
    if request.node.function.__name__ == "test_cute_dsl_pinned_recipe_matches_env":
        pytest.skip(
            "SM107 gather grouped GEMM has no a_per_token_scale pointer "
            "(11 wrapper pointers vs Blackwell's 12)"
        )


def is_sm100_family():
    """Check for the SM100 family: Blackwell SM100/SM103 and Rubin SM107.

    Upstream narrows this to SM100/SM103 on the grounds that "CuteDSL MoE
    NVFP4 does not target Rubin SM107"; on feat_sm107 we keep SM107 in the
    family. SM107 is compute capability 10.7 and the JIT compiles it against
    the sm100f family target (``map_sm107_to_100f``), and the rest of the MoE
    /GEMM suite already spells the family ``((10, 0), (10, 3), (10, 7))`` -
    see ``_sm100_family`` in tests/moe/test_unified_moe_mxfp4.py. Deliberate
    divergence from main; see pluh/scripts/MERGE_RULES.md.
    """
    if not torch.cuda.is_available():
        return False
    props = torch.cuda.get_device_properties(0)
    return (props.major, props.minor) in ((10, 0), (10, 3), (10, 7))


def is_sm107():
    """Check for Rubin (SM107)."""
    if not torch.cuda.is_available():
        return False
    props = torch.cuda.get_device_properties(0)
    return props.major == 10 and props.minor == 7


# feat_sm107 tests below still reference the older ``is_sm10x`` spelling.
is_sm10x = is_sm100_family


# Skip decorators
cute_dsl_available = pytest.mark.skipif(
    not is_cute_dsl_available(), reason="CuteDSL not available"
)
sm100_required = pytest.mark.skipif(
    not is_sm100_family(),
    reason="Requires CuteDSL MoE target SM100, SM103 or SM107",
)
sm10x_required = sm100_required

mxfp8_required = pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability(0) in ((10, 0), (10, 3))
    ),
    reason="W4A8 CuTe-DSL MoE requires SM100 or SM103",
)


_MOE_QUANT_MODES = ("w4a4", "w4a16")


_MOE_QUANT_MODE_CASES = (
    pytest.param("w4a4", False, id="w4a4-per-tensor"),
    pytest.param("w4a4", True, id="w4a4-per-token"),
    pytest.param("w4a16", False, id="w4a16"),
)
_MOE_QUANT_FINALIZE_CASES = (
    pytest.param("w4a4", False, False, False, id="w4a4-per-tensor-unfused"),
    pytest.param("w4a4", False, True, False, id="w4a4-per-tensor-fused"),
    pytest.param("w4a4", True, False, False, id="w4a4-per-token-unfused"),
    pytest.param("w4a4", True, True, False, id="w4a4-per-token-fused"),
    pytest.param("w4a16", False, False, False, id="w4a16-unfused"),
    pytest.param("w4a4", False, False, True, id="swap-ab-w4a4-per-tensor"),
    pytest.param("w4a4", True, False, True, id="swap-ab-w4a4-per-token"),
    pytest.param("w4a16", False, False, True, id="swap-ab-w4a16"),
)


def _use_fused_finalize_for_quant_mode(quant_mode, swap_ab=False):
    if quant_mode == "w4a4":
        return not swap_ab
    elif quant_mode == "w4a16":
        return False
    else:
        raise ValueError(f"Unsupported test quant_mode {quant_mode!r}")


def _prepare_moe_quant_mode_inputs(
    tensors: dict,
    quant_mode: str,
) -> tuple[dict, dict]:
    """Select API and reference inputs for a shared MoE test case."""
    if quant_mode == "w4a4":
        return (
            {
                "x": tensors["x"],
                "x_sf": tensors["x_sf"],
                "fc2_input_scale": tensors["fc2_input_scale"],
                "per_token_scale": tensors["x_per_token_scale"],
            },
            {
                "hidden_states": tensors["x_ref"].float(),
                "gemm1_weights": tensors["w1_weight_bf16"].float(),
                "gemm2_weights": tensors["w2_weight_bf16"].float(),
                "gemm1_alpha": tensors["w1_alpha"],
                "gemm2_alpha": tensors["w2_alpha"],
                "fc2_input_scale": tensors["fc2_input_scale"],
                "use_per_token_activation": tensors["x_per_token_scale"] is not None,
            },
        )
    elif quant_mode == "w4a16":
        return (
            {
                "x": tensors["x_bf16"],
                "x_sf": None,
                "fc2_input_scale": None,
                "per_token_scale": None,
            },
            {},
        )
    elif quant_mode in ("w4a8", "mxfp8"):
        return (
            {
                "x": tensors["x"],
                "x_sf": tensors["x_sf"],
                "fc2_input_scale": None,
                "per_token_scale": None,
            },
            {},
        )
    else:
        raise ValueError(f"Unsupported test quant_mode {quant_mode!r}")


def _compute_moe_quant_mode_reference(tensors, quant_mode, swap_ab=False, **kwargs):
    reference_keys = (
        "activation_type",
        "local_expert_offset",
        "swiglu_alpha",
        "swiglu_beta",
        "swiglu_limit",
        "situ_beta",
        "situ_linear_beta",
        "token_selected_experts",
        "token_final_scales",
    )
    if quant_mode == "w4a16":
        # The shared oracle reads the actual packed E2M1 weights and E4M3 scale
        # planes, preserving alpha, activation and combine rounding separately.
        return split_w4a16_reference_from_tensors(
            tensors,
            swap_ab=swap_ab,
            **{key: kwargs[key] for key in reference_keys if key in kwargs},
        )
    elif quant_mode in ("w4a4", "w4a8", "mxfp8"):
        if swap_ab:
            # Use the packed operands consumed by the kernel, not the
            # factory's original, unquantized *_bf16 weights.
            inputs = {
                key: tensors[key]
                for key in (
                    "x",
                    "x_sf",
                    "token_selected_experts",
                    "token_final_scales",
                    "w1_weight",
                    "w1_weight_sf",
                    "w1_alpha",
                    "fc2_input_scale",
                    "w2_weight",
                    "w2_weight_sf",
                    "w2_alpha",
                )
            }
            inputs.update({key: kwargs[key] for key in reference_keys if key in kwargs})
            inputs["clamped_relu2_limit"] = kwargs.get("clamped_relu2_limit")
            if quant_mode == "w4a4":
                reference_config = dict(
                    per_token_scale=tensors["x_per_token_scale"],
                    nvfp4_4over6_config=(
                        resolve_nvfp4_4over6()
                        if tensors["x_per_token_scale"] is not None
                        else None
                    ),
                    disable_fp4_quant_fast_math=env_flag_enabled(
                        "FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH"
                    ),
                )
            elif quant_mode == "w4a8":
                reference_config = dict(
                    a_dtype="float8_e4m3fn", b_dtype="float4_e2m1fn", sf_vec_size=32
                )
            elif quant_mode == "mxfp8":
                reference_config = dict(
                    a_dtype="float8_e4m3fn", b_dtype="float8_e4m3fn", sf_vec_size=32
                )
            else:
                raise ValueError(f"Unsupported test quant_mode {quant_mode!r}")
            return swap_ab_reference.cute_dsl_moe_reference(
                **inputs, swap_ab=True, **reference_config
            )
        if quant_mode == "w4a4":
            return compute_reference_moe_fp4(**kwargs)
        raise ValueError("MXFP accuracy cases require swap_ab")
    else:
        raise ValueError(f"Unsupported test quant_mode {quant_mode!r}")


def _assert_moe_quant_mode_reference(actual, expected, quant_mode, swap_ab=False):
    if quant_mode == "w4a16":
        assert_w4a16_bits(actual, expected)
    elif quant_mode in ("w4a4", "w4a8", "mxfp8"):
        if swap_ab:
            assert_cute_dsl_moe_bits(actual, expected)
        elif quant_mode == "w4a4":
            passed, percent_within, atol = check_accuracy(actual, expected)
            assert passed, (
                f"Only {percent_within * 100:.2f}% within tolerance (atol={atol:.4f})"
            )
        else:
            raise ValueError("MXFP accuracy cases require swap_ab")
    else:
        raise ValueError(f"Unsupported test quant_mode {quant_mode!r}")


def test_geglu_tanh_activation_is_supported():
    activation_type, gated = normalize_cute_dsl_moe_activation_type(
        ActivationType.GegluTanh
    )
    assert activation_type == ActivationType.GegluTanh
    assert gated


def test_w4a4_and_w4a8_use_distinct_tuner_cache_keys():
    from flashinfer.fused_moe.cute_dsl.tuner import CuteDslFusedMoERunner

    kwargs = dict(
        forward_impl=lambda *args, **kwargs: None,
        num_experts=8,
        top_k=2,
        num_local_experts=8,
    )
    w4a4 = CuteDslFusedMoERunner(**kwargs, quant_mode="w4a4")
    w4a8 = CuteDslFusedMoERunner(**kwargs, quant_mode="w4a8")
    assert hash(w4a4) != hash(w4a8)
    assert w4a4.get_cache_key_extras([]) != w4a8.get_cache_key_extras([])


@pytest.mark.parametrize(
    "activation_type,situ_beta,situ_linear_beta,error",
    [
        (ActivationType.Swiglu, None, 1.0, "requires situ_beta"),
        (ActivationType.Swiglu, 0.0, None, "positive and finite"),
        (
            ActivationType.GegluTanh,
            1.0,
            None,
            "require ActivationType.Swiglu",
        ),
    ],
)
def test_invalid_situ_config(activation_type, situ_beta, situ_linear_beta, error: str):
    with pytest.raises(ValueError, match=error):
        validate_cute_dsl_moe_situ_config(activation_type, situ_beta, situ_linear_beta)


def test_clamped_relu2_activation_is_non_gated():
    activation_type, gated = normalize_cute_dsl_moe_activation_type(
        ActivationType.ClampedRelu2
    )
    assert activation_type == ActivationType.ClampedRelu2
    assert not gated


def _limit(value=1.0, shape=(1,), dtype=torch.float32):
    return torch.full(shape, value, dtype=dtype)


# Error cases and error text mirror cutlass_fused_moe's ClampedRelu2 checks.
@pytest.mark.parametrize(
    "activation_type,limit,error",
    [
        (
            ActivationType.ClampedRelu2,
            None,
            "requires a one-element clamped_relu2_limit tensor",
        ),
        (ActivationType.ClampedRelu2, _limit(shape=(2,)), r"shape \(1,\), got \(2,\)"),
        (ActivationType.ClampedRelu2, _limit(shape=()), r"shape \(1,\), got \(\)"),
        (
            ActivationType.ClampedRelu2,
            _limit(dtype=torch.float16),
            "Invalid dtype of ClampedRelu2 clamped_relu2_limit",
        ),
        (
            ActivationType.Relu2,
            _limit(),
            "supported only with ActivationType.ClampedRelu2",
        ),
        (
            ActivationType.Swiglu,
            _limit(),
            "supported only with ActivationType.ClampedRelu2",
        ),
    ],
)
def test_invalid_clamped_relu2_config(activation_type, limit, error):
    with pytest.raises(ValueError, match=error):
        validate_cute_dsl_moe_clamped_relu2_config(activation_type, limit)


def test_clamped_relu2_limit_must_be_on_input_device():
    with pytest.raises(ValueError, match="Invalid device of ClampedRelu2"):
        validate_cute_dsl_moe_clamped_relu2_config(
            ActivationType.ClampedRelu2, _limit(), torch.device("cuda", 0)
        )


def test_clamped_relu2_runner_validation():
    from flashinfer.fused_moe.cute_dsl.tuner import CuteDslFusedMoERunner

    kwargs = dict(
        forward_impl=lambda *args, **kwargs: None,
        num_experts=8,
        top_k=2,
        num_local_experts=8,
    )
    with pytest.raises(ValueError, match="requires a one-element"):
        CuteDslFusedMoERunner(**kwargs, activation_type=ActivationType.ClampedRelu2)
    with pytest.raises(ValueError, match="supported only with .*ClampedRelu2"):
        CuteDslFusedMoERunner(
            **kwargs, activation_type=ActivationType.Relu2, clamped_relu2_limit=_limit()
        )


def test_w4a16_runner_rejects_clamped_relu2():
    from flashinfer.fused_moe.cute_dsl.tuner import CuteDslFusedMoEW4A16Runner

    with pytest.raises(ValueError, match="Unsupported activation_type .* W4A16"):
        CuteDslFusedMoEW4A16Runner(
            num_experts=8,
            top_k=2,
            num_local_experts=8,
            activation_type=ActivationType.ClampedRelu2,
        )


@pytest.mark.parametrize("quant_mode", ["w4a4", "w4a8", "mxfp8"])
def test_clamped_relu2_limit_value_not_in_autotuner_cache_key(quant_mode: str):
    from flashinfer.fused_moe.cute_dsl.tuner import CuteDslFusedMoERunner

    kwargs = dict(
        forward_impl=lambda *args, **kwargs: None,
        num_experts=8,
        top_k=2,
        num_local_experts=8,
        quant_mode=quant_mode,
    )
    relu2 = CuteDslFusedMoERunner(**kwargs, activation_type=ActivationType.Relu2)
    clamped = [
        CuteDslFusedMoERunner(
            **kwargs,
            activation_type=ActivationType.ClampedRelu2,
            clamped_relu2_limit=_limit(value),
        )
        for value in (1.0, 2.0)
    ]
    # The activation type distinguishes ClampedRelu2 from Relu2 ...
    assert hash(relu2) != hash(clamped[0])
    assert relu2.get_cache_key_extras([]) != clamped[0].get_cache_key_extras([])
    # ... but the limit is read at runtime, so its value is not part of the key.
    assert hash(clamped[0]) == hash(clamped[1])
    assert clamped[0].get_cache_key_extras([]) == clamped[1].get_cache_key_extras([])


@pytest.mark.parametrize("quant_mode", _MOE_QUANT_MODES)
def test_situ_changes_autotuner_cache_key(quant_mode: str):
    from flashinfer.fused_moe.cute_dsl.tuner import (
        CuteDslFusedMoERunner,
        CuteDslFusedMoEW4A16Runner,
    )

    kwargs = {
        "num_experts": 8,
        "top_k": 2,
        "num_local_experts": 8,
    }
    if quant_mode == "w4a4":
        runner_cls = CuteDslFusedMoERunner
        kwargs["forward_impl"] = lambda *args, **kwargs: None
    elif quant_mode == "w4a16":
        runner_cls = CuteDslFusedMoEW4A16Runner
    else:
        raise ValueError(f"Unsupported test quant_mode {quant_mode!r}")

    swiglu_runner = runner_cls(**kwargs)
    situ_runner = runner_cls(**kwargs, situ_beta=1.0)
    situ_beta_runner = runner_cls(**kwargs, situ_beta=2.0)
    situ_linear_runner = runner_cls(**kwargs, situ_beta=1.0, situ_linear_beta=1.5)
    runners = [swiglu_runner, situ_runner, situ_beta_runner, situ_linear_runner]
    assert len({hash(runner) for runner in runners}) == len(runners)
    assert len({runner.get_cache_key_extras([]) for runner in runners}) == len(runners)


@cute_dsl_available
@pytest.mark.parametrize(
    "swap_ab,k,tile_size",
    [
        pytest.param(False, k, tile_m, id=f"legacy-k{k}-m{tile_m}")
        for k in (128, 256, 384, 512)
        for tile_m in (128, 256)
    ]
    + [
        pytest.param(True, k, tile_n, id=f"swap-ab-k{k}-n{tile_n}")
        for k in (64, 128, 192, 256, 384, 512)
        for tile_n in (16, 32, 64, 128, 256)
    ],
)
@pytest.mark.parametrize("num_tokens", [1, 17])
def test_gather_gemm_k_tail(swap_ab, k, num_tokens, tile_size):
    if not torch.cuda.is_available() or get_compute_capability(
        torch.device("cuda")
    ) not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("Requires Blackwell SM100 or SM103")

    if swap_ab:
        from flashinfer.fused_moe.cute_dsl.blackwell.moe_swap_ab import (
            launch_gather_gemm,
        )

        mma_tiler_mn = (128, tile_size)
        cluster_shape_mn = (1, 1)
    else:
        from flashinfer.fused_moe.cute_dsl.blockscaled_contiguous_gather_grouped_gemm_act_fusion import (
            blockscaled_contiguous_gather_grouped_gemm_act_fusion as launch_gather_gemm,
        )

        mma_tiler_mn = (tile_size, 128)
        cluster_shape_mn = (tile_size // 128, 1)

    device = "cuda"
    n = 256
    # Two FP4 ones per byte. An extra row keeps the old kernel's tail reads
    # inside allocated storage, so a failure cannot poison the CUDA context.
    a_storage = torch.full(
        (num_tokens + 1, k // 2), 0x22, dtype=torch.uint8, device=device
    )
    a = a_storage[:num_tokens]
    # E4M3 1.0 = 0x38; 0x7f is NaN. Reading the extra scale row must not
    # contaminate the last real row, even though the weight K tail is zero.
    scale_storage = torch.full(
        (num_tokens + 1, k // 16), 0x7F, dtype=torch.uint8, device=device
    )
    a_scale = scale_storage[:num_tokens]
    a_scale.fill_(0x38)
    b = torch.full((1, n, k // 2), 0x22, dtype=torch.uint8, device=device)
    b_scale = torch.full(
        (32, 4, n // 128, 4, k // 64, 1), 0x38, dtype=torch.uint8, device=device
    )
    num_tiles = (num_tokens + tile_size - 1) // tile_size
    mapping = torch.full((num_tiles * tile_size,), -1, dtype=torch.int32, device=device)
    mapping[:num_tokens] = torch.arange(num_tokens - 1, -1, -1, device=device)

    output, _ = launch_gather_gemm(
        a=a,
        b=b,
        a_scale=a_scale,
        b_scale=b_scale,
        alpha=torch.full((1,), 1.0 / k, device=device),
        tile_idx_to_expert_idx=torch.zeros(num_tiles, dtype=torch.int32, device=device),
        tile_idx_to_mn_limit=torch.full(
            (num_tiles,), num_tokens, dtype=torch.int32, device=device
        ),
        token_id_mapping=mapping,
        num_non_exiting_tiles=torch.tensor(
            [num_tiles], dtype=torch.int32, device=device
        ),
        topk=1,
        c_dtype="bfloat16",
        mma_tiler_mn=mma_tiler_mn,
        cluster_shape_mn=cluster_shape_mn,
        enable_pdl=False,
    )
    # Both projections are dot(ones, ones) / K = 1, hence SwiGLU = sigmoid(1).
    expected = torch.full_like(
        output[:num_tokens], torch.sigmoid(torch.tensor(1.0)).item()
    )
    assert_cute_dsl_moe_bits(output[:num_tokens], expected)


@cute_dsl_available
@pytest.mark.parametrize("output_dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("arch", ["blackwell", "rubin"])
def test_tuner_checks_gemm2_output_dtype(monkeypatch, output_dtype, arch):
    from flashinfer.cute_dsl.utils import (
        is_rubin_cute_dsl_available,
        torch_to_cutlass_dtype,
    )
    from flashinfer.fused_moe.cute_dsl import tuner

    if arch == "rubin":
        if not is_rubin_cute_dsl_available():
            pytest.skip("Rubin requires CuTe DSL 4.8")
        from flashinfer.fused_moe.cute_dsl.rubin import (
            Sm107BlockScaledContiguousGroupedGemmFinalizeFusionKernel as kernel,
        )

        tactic = tuner.DEFAULT_RUBIN_MOE_TACTIC
        dtype_arg = "c_dtype"
    else:
        from flashinfer.fused_moe.cute_dsl.blackwell import (
            Sm100BlockScaledContiguousGroupedGemmFinalizeFusionKernel as kernel,
        )

        tactic = tuner.DEFAULT_BLACKWELL_MOE_TACTIC
        dtype_arg = "out_dtype"

    can_implement = kernel.can_implement
    checked_dtypes = []

    def check_output_dtype(**kwargs):
        checked_dtypes.append(kwargs[dtype_arg])
        return can_implement(**kwargs)

    monkeypatch.setattr(kernel, "can_implement", check_output_dtype)
    monkeypatch.setattr(tuner, "_get_arch_tactics", lambda: [tactic])
    inputs = [None] * 11
    inputs[0] = torch.empty((128, 128), dtype=torch.uint8)
    inputs[3] = torch.ones((128, 1), dtype=torch.float32)
    inputs[4] = torch.empty((1, 512, 128), dtype=torch.uint8)
    inputs[8] = torch.empty((1, 256, 128), dtype=torch.uint8)
    runner = tuner.CuteDslFusedMoERunner(
        forward_impl=lambda **kwargs: None,
        num_experts=1,
        top_k=1,
        num_local_experts=1,
        output_dtype=output_dtype,
    )
    assert runner.get_valid_tactics(inputs, profile=None) == [tactic]
    assert checked_dtypes == [torch_to_cutlass_dtype(output_dtype)]


@cute_dsl_available
@pytest.mark.parametrize(
    "output_dtype,use_fused_finalize,expected",
    [
        (torch.bfloat16, True, ["plain", "swizzle", "store_warps", "l2_hints"]),
        (torch.bfloat16, False, ["plain", "swizzle", "store_warps"]),
        (torch.float16, True, ["plain", "swizzle", "store_warps"]),
        (torch.float32, True, ["plain", "swizzle"]),
    ],
)
def test_tuner_filters_gemm2_epilogue_tactics(
    monkeypatch, output_dtype, use_fused_finalize, expected
):
    """Store-warp tactics need two 16-bit C stages in shared memory, and the
    L2 hints apply only to the fused BF16 reduce."""
    from flashinfer.fused_moe.cute_dsl import tuner

    gemm1 = ((256, 256), (2, 1), False)
    tactics = {
        "plain": (256, gemm1, ((256, 256), (2, 1), False)),
        "swizzle": (256, gemm1, ((256, 256), (2, 1), True, (1, 0, 4))),
        "store_warps": (256, gemm1, ((256, 256), (2, 1), True, (2, 2, 4))),
        "l2_hints": (256, gemm1, ((256, 256), (2, 1), True, (2, 2, 4, True))),
    }
    for tactic in tactics.values():
        assert tactic in tuner.ALL_BLACKWELL_MOE_TACTICS
    monkeypatch.setattr(tuner, "_get_arch_tactics", lambda: list(tactics.values()))

    inputs = [None] * 11
    inputs[0] = torch.empty((128, 128), dtype=torch.uint8)
    inputs[3] = torch.ones((128, 1), dtype=torch.float32)
    inputs[4] = torch.empty((1, 512, 128), dtype=torch.uint8)
    inputs[8] = torch.empty((1, 256, 128), dtype=torch.uint8)
    runner = tuner.CuteDslFusedMoERunner(
        forward_impl=lambda **kwargs: None,
        num_experts=1,
        top_k=1,
        num_local_experts=1,
        output_dtype=output_dtype,
        use_fused_finalize=use_fused_finalize,
    )
    assert runner.get_valid_tactics(inputs, profile=None) == [
        tactics[name] for name in expected
    ]


def test_localized_runner_uses_shard_shapes_and_separate_cache_key():
    from flashinfer.fused_moe.cute_dsl.tuner import (
        CuteDslFusedMoERunner,
    )

    full_w1 = torch.empty((2, 1024, 2048), dtype=torch.uint8)
    full_w2 = torch.empty((2, 2048, 512), dtype=torch.uint8)
    shards = [
        {
            "w1_weight": torch.empty((2, 512, 2048), dtype=torch.uint8),
            "w2_weight": torch.empty((2, 1024, 512), dtype=torch.uint8),
        }
        for _ in range(2)
    ]
    inputs = [None] * 11
    inputs[4], inputs[8] = full_w1, full_w2
    kwargs = {
        "forward_impl": lambda **kwargs: kwargs,
        "num_experts": 2,
        "top_k": 1,
        "num_local_experts": 2,
        "use_cuda_graph": True,
    }
    full_runner = CuteDslFusedMoERunner(**kwargs)
    localized_runner = CuteDslFusedMoERunner(
        **kwargs,
        localized_weights=shards,
        localized_streams=[object(), object()],
        localized_sm_count=100,
    )

    tuning_w1, tuning_w2 = full_runner._weights_for_tuning(inputs)
    assert tuning_w1 is full_w1
    assert tuning_w2 is full_w2
    tuning_w1, tuning_w2 = localized_runner._weights_for_tuning(inputs)
    assert tuning_w1 is shards[0]["w1_weight"]
    assert tuning_w2 is shards[0]["w2_weight"]
    assert localized_runner.tuning_config.use_cuda_graph
    assert full_runner.get_cache_key_extras(inputs) != (
        localized_runner.get_cache_key_extras(inputs)
    )


@pytest.mark.parametrize(
    "runner_name",
    ["CuteDslFusedMoERunner", "CuteDslFusedMoEW4A16Runner"],
)
def test_swap_ab_defaults_to_cuda_graph_cold_l2_autotuning(runner_name: str):
    from flashinfer.fused_moe.cute_dsl.tuner import (
        CuteDslFusedMoERunner,
        CuteDslFusedMoEW4A16Runner,
    )

    kwargs = dict(
        num_experts=8,
        top_k=2,
        num_local_experts=8,
    )
    if runner_name == "CuteDslFusedMoERunner":
        runner_cls = CuteDslFusedMoERunner
        kwargs["forward_impl"] = lambda **kwargs: None
    else:
        runner_cls = CuteDslFusedMoEW4A16Runner

    default_runner = runner_cls(**kwargs)
    swap_ab_runner = runner_cls(**kwargs, swap_ab=True)
    swap_ab_eager = runner_cls(**kwargs, swap_ab=True, use_cuda_graph=False)
    explicit_cg = runner_cls(**kwargs, swap_ab=False, use_cuda_graph=True)

    assert not default_runner.use_cuda_graph
    assert not default_runner.tuning_config.use_cuda_graph
    assert default_runner.tuning_config.use_cold_l2_cache

    assert swap_ab_runner.use_cuda_graph
    assert swap_ab_runner.tuning_config.use_cuda_graph
    assert swap_ab_runner.tuning_config.use_cold_l2_cache

    assert not swap_ab_eager.use_cuda_graph
    assert not swap_ab_eager.tuning_config.use_cuda_graph
    assert swap_ab_runner.get_cache_key_extras(
        []
    ) != swap_ab_eager.get_cache_key_extras([])
    assert hash(swap_ab_runner) != hash(swap_ab_eager)

    assert explicit_cg.use_cuda_graph
    assert explicit_cg.tuning_config.use_cuda_graph
    assert explicit_cg.get_cache_key_extras([]) != default_runner.get_cache_key_extras(
        []
    )
    assert hash(explicit_cg) != hash(default_runner)


@pytest.mark.parametrize("swap_ab", [False, True])
@pytest.mark.parametrize("autotune_use_cuda_graph", [False, True])
def test_w4a16_cuda_graph_autotune_forwarding(
    monkeypatch, swap_ab: bool, autotune_use_cuda_graph: bool
):
    from flashinfer.fused_moe.cute_dsl import fused_moe as fused_moe_module
    from flashinfer.fused_moe import prepare as prepare_module

    monkeypatch.setattr(
        fused_moe_module, "_require_cute_dsl_arch_for", lambda *a, **k: None
    )
    monkeypatch.setattr(
        prepare_module, "_cute_dsl_gated_weight_group_size", lambda *a, **k: 16
    )

    created = []

    class RecordingW4A16Runner:
        def __init__(self, **kwargs):
            created.append(kwargs)
            self.tuning_config = object()

        def __call__(self, inputs, **kwargs):
            return inputs[-1]

    class StubTuner:
        is_tuning_mode = False

        def choose_one(self, op_name, runners, tuning_config, inputs, **kwargs):
            return runners[0], ("selected",)

    with monkeypatch.context() as mp:
        mp.setattr(fused_moe_module, "CuteDslFusedMoEW4A16Runner", RecordingW4A16Runner)
        mp.setattr(fused_moe_module.AutoTuner, "get", staticmethod(lambda: StubTuner()))

        fused_moe_module.cute_dsl_fused_moe(
            x=torch.empty((2, 16), dtype=torch.bfloat16),
            x_sf=None,
            token_selected_experts=torch.zeros((2, 1), dtype=torch.int32),
            token_final_scales=torch.ones((2, 1), dtype=torch.float32),
            w1_weight=torch.empty((1, 32, 8), dtype=torch.uint8),
            w1_weight_sf=torch.empty((1, 32, 1), dtype=torch.uint8),
            w1_alpha=torch.ones(1, dtype=torch.float32),
            fc2_input_scale=None,
            w2_weight=torch.empty((1, 16, 8), dtype=torch.uint8),
            w2_weight_sf=torch.empty((1, 16, 1), dtype=torch.uint8),
            w2_alpha=torch.ones(1, dtype=torch.float32),
            num_experts=1,
            top_k=1,
            quant_mode="w4a16",
            swap_ab=swap_ab,
            autotune_use_cuda_graph=autotune_use_cuda_graph,
        )

    assert len(created) == 1
    assert created[0]["use_cuda_graph"] is (autotune_use_cuda_graph or swap_ab)

    wrapper = fused_moe_module.CuteDslMoEWrapper(
        num_experts=8,
        top_k=2,
        hidden_size=16,
        intermediate_size=16,
        use_cuda_graph=False,
        quant_mode="w4a16",
        swap_ab=swap_ab,
        device="cpu",
    )
    assert wrapper._w4a16_runner is not None
    assert wrapper._w4a16_runner.use_cuda_graph is swap_ab
    assert wrapper._w4a16_runner.tuning_config.use_cuda_graph is swap_ab


def test_localized_runner_injects_localized_execution_resources():
    from flashinfer.fused_moe.cute_dsl.tuner import (
        DEFAULT_BLACKWELL_MOE_TACTIC,
        CuteDslFusedMoERunner,
    )

    captured = {}
    shards = [
        {
            "w1_weight": torch.empty((2, 512, 2048), dtype=torch.uint8),
            "w2_weight": torch.empty((2, 1024, 512), dtype=torch.uint8),
        }
        for _ in range(2)
    ]
    streams = [object(), object()]
    memset_stream = object()
    runner = CuteDslFusedMoERunner(
        forward_impl=lambda **kwargs: captured.update(kwargs) or "result",
        num_experts=2,
        top_k=1,
        num_local_experts=2,
        localized_weights=shards,
        localized_streams=streams,
        localized_sm_count=100,
        localized_memset_stream=memset_stream,
    )
    inputs = [object()] * 12

    assert runner(inputs, tactic=DEFAULT_BLACKWELL_MOE_TACTIC) == "result"
    assert captured["localized_weights"] is shards
    assert captured["localized_streams"] is streams
    assert captured["localized_memset_stream"] is memset_stream
    assert captured["sm_count"] == 100


@cute_dsl_available
def test_adaptive_localization_executes_autotuner_selected_runner(monkeypatch):
    from flashinfer.fused_moe.cute_dsl import fused_moe as fused_moe_module

    created_runners = []

    class FakeRunner:
        def __init__(self, **kwargs):
            self.localized_weights = kwargs.get("localized_weights")
            self.tuning_config = object()
            self.calls = []
            created_runners.append(self)

        def __call__(self, inputs, tactic, **kwargs):
            self.calls.append((inputs, tactic, kwargs))
            return self

    class FakeTuner:
        is_tuning_mode = False

        def choose_one(self, op_name, runners, tuning_config, inputs, **kwargs):
            assert op_name.endswith("::AdaptiveLocalized")
            assert len(runners) == 2
            assert runners[0].localized_weights is not None
            assert runners[1].localized_weights is None
            assert tuning_config is runners[0].tuning_config
            return runners[1], "full-path-tactic"

    class FakeAutoTuner:
        @staticmethod
        def get():
            return FakeTuner()

    monkeypatch.setattr(fused_moe_module, "AutoTuner", FakeAutoTuner)
    monkeypatch.setattr(fused_moe_module, "CuteDslFusedMoERunner", FakeRunner)
    monkeypatch.setattr(
        fused_moe_module, "_require_cute_dsl_arch_for", lambda *args, **kwargs: None
    )

    tensor = torch.empty((1, 1), dtype=torch.uint8)
    selected_runner = fused_moe_module.cute_dsl_fused_moe_nvfp4(
        x=tensor,
        x_sf=tensor,
        token_selected_experts=torch.zeros((1, 1), dtype=torch.int32),
        token_final_scales=torch.ones((1, 1), dtype=torch.float32),
        w1_weight=tensor,
        w1_weight_sf=tensor,
        w1_alpha=torch.ones(1),
        fc2_input_scale=torch.ones(1),
        w2_weight=tensor,
        w2_weight_sf=tensor,
        w2_alpha=torch.ones(1),
        num_experts=1,
        top_k=1,
        moe_output=torch.empty((1, 1), dtype=torch.bfloat16),
        localized_weights=[
            {"w1_weight": tensor, "w2_weight": tensor},
            {"w1_weight": tensor, "w2_weight": tensor},
        ],
        localized_streams=[object(), object()],
        localized_sm_count=100,
        localized_allow_nonlocalized=True,
    )

    assert selected_runner is created_runners[1]
    assert created_runners[0].calls == []
    assert created_runners[1].calls[0][1] == "full-path-tactic"


# =============================================================================
# Test Class: GEMM input validation
# =============================================================================


@cute_dsl_available
@pytest.mark.parametrize("domain_id", [0, 1])
@pytest.mark.parametrize("buffer_name", ["out", "out_scale"])
@pytest.mark.parametrize(
    "invalid_kind,exception,match",
    [
        ("missing", ValueError, "caller-provided full-width"),
        ("half_width", ValueError, "must have shape"),
        ("dtype", TypeError, "dtype torch.uint8"),
        ("device", ValueError, "must be on cuda:0"),
        ("other_gpu", ValueError, "must be on cuda:0"),
        ("contiguous", ValueError, "must be contiguous"),
        (None, None, None),
    ],
)
def test_localized_gather_validates_shared_buffers_before_allocation(
    monkeypatch, domain_id, buffer_name, invalid_kind, exception, match
):
    from torch._subclasses.fake_tensor import FakeTensorMode

    from flashinfer.fused_moe.cute_dsl import (
        blockscaled_contiguous_gather_grouped_gemm_act_fusion as module,
    )

    # Fake tensors exercise device/stride metadata without requiring Rubin or
    # launching kernels with deliberately malformed output buffers.
    with FakeTensorMode():
        kwargs = {
            "a": torch.empty((4, 64), dtype=torch.uint8, device="cuda:0"),
            "b": torch.empty((2, 512, 64), dtype=torch.uint8, device="cuda:0"),
            "token_id_mapping": torch.empty(128, dtype=torch.int32, device="cuda:0"),
            "out": torch.empty((128, 256), dtype=torch.uint8, device="cuda:0"),
            "out_scale": torch.empty(
                (32, 4, 1, 4, 8, 1), dtype=torch.uint8, device="cuda:0"
            ),
        }
        shape = list(kwargs[buffer_name].shape)
        if invalid_kind == "missing":
            kwargs[buffer_name] = None
        elif invalid_kind == "half_width":
            shape[1 if buffer_name == "out" else 4] //= 2
            kwargs[buffer_name] = torch.empty(shape, dtype=torch.uint8, device="cuda:0")
        elif invalid_kind == "dtype":
            kwargs[buffer_name] = torch.empty(
                shape, dtype=torch.float32, device="cuda:0"
            )
        elif invalid_kind in ("device", "other_gpu"):
            kwargs[buffer_name] = torch.empty(
                shape,
                dtype=torch.uint8,
                device="cpu" if invalid_kind == "device" else "cuda:1",
            )
        elif invalid_kind == "contiguous":
            shape[-1] *= 2
            kwargs[buffer_name] = torch.empty(
                shape, dtype=torch.uint8, device="cuda:0"
            )[..., ::2]

    monkeypatch.setattr(module, "get_compute_capability", lambda device: (10, 7))

    class ValidationPassed(Exception):
        pass

    def stop_before_kernel_setup(*args, **kwargs):
        raise ValidationPassed

    def forbid_allocation(*args, **kwargs):
        pytest.fail("localized output validation must precede allocation")

    monkeypatch.setattr(module, "get_cutlass_dtype", stop_before_kernel_setup)
    monkeypatch.setattr(torch, "empty", forbid_allocation)
    # These operands are not read until kernel setup; only output validation
    # is under test here.
    kwargs.update(
        a_scale=None,
        b_scale=None,
        alpha=None,
        tile_idx_to_expert_idx=None,
        tile_idx_to_mn_limit=None,
        num_non_exiting_tiles=None,
        global_scale=object(),
        c_dtype="float4_e2m1fn",
        quantize_output=True,
        domain_id=domain_id,
        mma_tiler=(128, 128, 128),
        mma_inst_shape=(128, 128, 64),
    )
    with pytest.raises(exception or ValidationPassed, match=match):
        module.blockscaled_contiguous_gather_grouped_gemm_act_fusion(**kwargs)


@cute_dsl_available
@pytest.mark.parametrize("domain_id", [-1, 0, 1])
@pytest.mark.parametrize(
    "invalid_kind,exception,match",
    [
        ("shape", ValueError, "must have shape"),
        ("dtype", TypeError, "must have dtype"),
        ("device", ValueError, "must be on cuda:0"),
        ("other_gpu", ValueError, "must be on cuda:0"),
        ("contiguous", ValueError, "must be contiguous"),
        (None, None, None),
    ],
)
def test_finalize_rejects_invalid_output_before_launch(
    monkeypatch, domain_id, invalid_kind, exception, match
):
    """Raw-pointer output writes require a contiguous buffer on the input device."""
    from types import SimpleNamespace

    from torch._subclasses.fake_tensor import FakeTensorMode

    from flashinfer.fused_moe.cute_dsl import (
        blockscaled_contiguous_grouped_gemm_finalize_fusion as module,
    )

    width = 256 if domain_id >= 0 else 128
    with FakeTensorMode():
        kwargs = {
            "a": torch.empty((128, 64), dtype=torch.uint8, device="cuda:0"),
            "b": torch.empty((2, 128, 64), dtype=torch.uint8, device="cuda:0"),
            "token_final_scales": torch.empty(
                (4, 1), dtype=torch.float32, device="cuda:0"
            ),
            "out": torch.empty((4, width), dtype=torch.bfloat16, device="cuda:0"),
        }
        if invalid_kind == "shape":
            kwargs["out"] = kwargs["out"][:, : width // 2]
        elif invalid_kind == "dtype":
            kwargs["out"] = torch.empty(
                (4, width), dtype=torch.float32, device="cuda:0"
            )
        elif invalid_kind in ("device", "other_gpu"):
            kwargs["out"] = torch.empty(
                (4, width),
                dtype=torch.bfloat16,
                device="cpu" if invalid_kind == "device" else "cuda:1",
            )
        elif invalid_kind == "contiguous":
            kwargs["out"] = torch.empty(
                (4, width * 2), dtype=torch.bfloat16, device="cuda:0"
            )[:, ::2]

    monkeypatch.setattr(module, "get_compute_capability", lambda device: (10, 7))
    monkeypatch.setattr(
        module,
        "_sm107_finalize_kernel_cls",
        lambda: SimpleNamespace(can_implement=lambda **kwargs: True),
    )

    class ValidationPassed(Exception):
        pass

    def stop_before_kernel_setup(*args, **kwargs):
        raise ValidationPassed

    # Stop valid inputs before hardware queries; malformed pointers never launch.
    monkeypatch.setattr(module, "get_num_sm", stop_before_kernel_setup)
    kwargs.update(
        a_scale=None,
        b_scale=None,
        alpha=None,
        tile_idx_to_expert_idx=None,
        num_non_exiting_tiles=None,
        tile_idx_to_mn_limit=None,
        permuted_idx_to_expanded_idx=None,
        a_dtype="float4_e2m1fn",
        b_dtype="float4_e2m1fn",
        domain_id=domain_id,
        mma_tiler=(128, 128, 128),
        mma_inst_shape=(128, 128, 64),
    )
    with pytest.raises(exception or ValidationPassed, match=match):
        module.blockscaled_contiguous_grouped_gemm_finalize_fusion(**kwargs)


@cute_dsl_available
@sm100_required
class TestKernelInputValidation:
    @staticmethod
    def _gather_kwargs():
        device = "cuda"
        return {
            "a": torch.empty((4, 64), dtype=torch.uint8, device=device),
            "b": torch.empty((2, 256, 64), dtype=torch.uint8, device=device),
            "a_scale": torch.empty(1, dtype=torch.uint8, device=device),
            "b_scale": torch.empty(1, dtype=torch.uint8, device=device),
            "alpha": torch.empty(2, dtype=torch.float32, device=device),
            "tile_idx_to_expert_idx": torch.empty(1, dtype=torch.int32, device=device),
            "tile_idx_to_mn_limit": torch.empty(1, dtype=torch.int32, device=device),
            "token_id_mapping": torch.empty(4, dtype=torch.int32, device=device),
            "num_non_exiting_tiles": torch.empty(1, dtype=torch.int32, device=device),
        }

    @staticmethod
    def _finalize_kwargs():
        device = "cuda"
        return {
            "a": torch.empty((4, 64), dtype=torch.uint8, device=device),
            "b": torch.empty((2, 128, 64), dtype=torch.uint8, device=device),
            "a_scale": torch.empty(1, dtype=torch.uint8, device=device),
            "b_scale": torch.empty(1, dtype=torch.uint8, device=device),
            "alpha": torch.empty(2, dtype=torch.float32, device=device),
            "tile_idx_to_expert_idx": torch.empty(1, dtype=torch.int32, device=device),
            "num_non_exiting_tiles": torch.empty(1, dtype=torch.int32, device=device),
            "tile_idx_to_mn_limit": torch.empty(1, dtype=torch.int32, device=device),
            "permuted_idx_to_expanded_idx": torch.empty(
                4, dtype=torch.int32, device=device
            ),
            "token_final_scales": torch.empty(
                (2, 2), dtype=torch.float32, device=device
            ),
        }

    @pytest.mark.parametrize("stage", ["gather", "finalize"])
    @pytest.mark.parametrize(
        ("invalid_kind", "match"),
        [
            ("device", "CUDA device"),
            ("dtype", "dtype torch.float32"),
            ("contiguous", "contiguous"),
            ("length", "must have shape"),
            ("rank", "must have shape"),
        ],
    )
    def test_rejects_invalid_per_token_scale(self, stage, invalid_kind, match):
        if stage == "gather":
            from flashinfer.fused_moe.cute_dsl.blockscaled_contiguous_gather_grouped_gemm_act_fusion import (
                blockscaled_contiguous_gather_grouped_gemm_act_fusion,
            )

            op = blockscaled_contiguous_gather_grouped_gemm_act_fusion
            kwargs = self._gather_kwargs()
        else:
            from flashinfer.fused_moe.cute_dsl.blockscaled_contiguous_grouped_gemm_finalize_fusion import (
                blockscaled_contiguous_grouped_gemm_finalize_fusion,
            )

            op = blockscaled_contiguous_grouped_gemm_finalize_fusion
            kwargs = self._finalize_kwargs()
            kwargs.update(a_dtype="float4_e2m1fn", b_dtype="float4_e2m1fn")

        expected_rows = kwargs["a"].shape[0]
        if invalid_kind == "device":
            per_token_scale = torch.ones(expected_rows, dtype=torch.float32)
        elif invalid_kind == "dtype":
            per_token_scale = torch.ones(
                expected_rows, dtype=torch.float16, device="cuda"
            )
        elif invalid_kind == "contiguous":
            per_token_scale = torch.ones(
                expected_rows * 2, dtype=torch.float32, device="cuda"
            )[::2]
        elif invalid_kind == "length":
            per_token_scale = torch.ones(
                expected_rows + 1, dtype=torch.float32, device="cuda"
            )
        else:
            per_token_scale = torch.ones(
                (2, expected_rows // 2), dtype=torch.float32, device="cuda"
            )

        with pytest.raises(ValueError, match=match):
            op(**kwargs, a_per_token_scale=per_token_scale)

    @pytest.mark.parametrize(
        ("stage", "name"),
        [("gather", "a"), ("gather", "a_scale"), ("finalize", "token_final_scales")],
    )
    def test_rejects_strided_inputs(self, stage, name):
        """Inputs read through a base pointer must be compact, not row windows."""
        if stage == "gather":
            from flashinfer.fused_moe.cute_dsl.blockscaled_contiguous_gather_grouped_gemm_act_fusion import (
                blockscaled_contiguous_gather_grouped_gemm_act_fusion,
            )

            op = blockscaled_contiguous_gather_grouped_gemm_act_fusion
            kwargs = self._gather_kwargs()
        else:
            from flashinfer.fused_moe.cute_dsl.blockscaled_contiguous_grouped_gemm_finalize_fusion import (
                blockscaled_contiguous_grouped_gemm_finalize_fusion,
            )

            op = blockscaled_contiguous_grouped_gemm_finalize_fusion
            kwargs = self._finalize_kwargs()
            kwargs.update(a_dtype="float4_e2m1fn", b_dtype="float4_e2m1fn")

        compact = kwargs[name]
        if compact.ndim == 1:
            compact = torch.empty(4, dtype=compact.dtype, device=compact.device)
            window = torch.empty(8, dtype=compact.dtype, device=compact.device)[::2]
        else:
            rows, cols = compact.shape
            window = torch.empty(
                (rows, cols * 2), dtype=compact.dtype, device=compact.device
            )[:, :cols]
        assert window.shape == compact.shape and not window.is_contiguous()
        kwargs[name] = window
        with pytest.raises(ValueError, match=f"{name} must be contiguous"):
            op(**kwargs)

    def test_unit_token_scales_accepts_strided_placeholder(self):
        """With unit_token_scales the kernel never reads token_final_scales, so
        a strided placeholder passes the layout check; the next check fails."""
        from flashinfer.fused_moe.cute_dsl.blockscaled_contiguous_grouped_gemm_finalize_fusion import (
            blockscaled_contiguous_grouped_gemm_finalize_fusion,
        )

        kwargs = self._finalize_kwargs()
        kwargs.update(a_dtype="float4_e2m1fn", b_dtype="float4_e2m1fn")
        kwargs["token_final_scales"] = torch.ones(
            (1, 1), dtype=torch.float32, device="cuda"
        ).expand(2, 2)
        bad_per_token_scale = torch.ones(
            kwargs["a"].shape[0], dtype=torch.float16, device="cuda"
        )
        with pytest.raises(ValueError, match="dtype torch.float32"):
            blockscaled_contiguous_grouped_gemm_finalize_fusion(
                **kwargs,
                unit_token_scales=True,
                a_per_token_scale=bad_per_token_scale,
            )

    @pytest.mark.parametrize("scale_name", ["out_scale", "global_scale"])
    def test_rejects_output_scales_for_non_fp4_output(self, scale_name):
        from flashinfer.fused_moe.cute_dsl.blockscaled_contiguous_gather_grouped_gemm_act_fusion import (
            blockscaled_contiguous_gather_grouped_gemm_act_fusion,
        )

        kwargs = self._gather_kwargs()
        kwargs[scale_name] = torch.ones(1, dtype=torch.float32, device="cuda")
        with pytest.raises(ValueError, match="only supported"):
            blockscaled_contiguous_gather_grouped_gemm_act_fusion(
                **kwargs, c_dtype="bfloat16"
            )

    @staticmethod
    def _swap_ab_inputs(num_tokens, scale_val=1.0):
        device = "cuda"
        k, n, tile_size = 128, 256, 128
        a = torch.full((num_tokens, k // 2), 0x22, dtype=torch.uint8, device=device)
        a_scale = torch.full(
            (num_tokens, k // 16), 0x38, dtype=torch.uint8, device=device
        )
        b = torch.full((1, n, k // 2), 0x22, dtype=torch.uint8, device=device)
        b_scale = torch.full(
            (32, 4, n // 128, 4, k // 64, 1), 0x38, dtype=torch.uint8, device=device
        )
        alpha = torch.full((1,), 1.0 / k, dtype=torch.float32, device=device)
        mapping = torch.full((tile_size,), -1, dtype=torch.int32, device=device)
        mapping[:num_tokens] = torch.arange(
            num_tokens, dtype=torch.int32, device=device
        )
        expert_idx = torch.zeros(1, dtype=torch.int32, device=device)
        mn_limit = torch.full((1,), num_tokens, dtype=torch.int32, device=device)
        num_tiles = torch.tensor([1], dtype=torch.int32, device=device)
        a2 = torch.full((tile_size, k // 2), 0x22, dtype=torch.uint8, device=device)
        a2_scale = torch.full(
            (32, 4, tile_size // 128, 4, k // 64, 1),
            0x38,
            dtype=torch.uint8,
            device=device,
        )
        scales = torch.full(
            (num_tokens, 1), scale_val, dtype=torch.float32, device=device
        )
        fin_map = torch.arange(num_tokens, dtype=torch.int32, device=device).view(
            num_tokens, 1
        )
        gather_kw = dict(
            a=a,
            b=b,
            a_scale=a_scale,
            b_scale=b_scale,
            alpha=alpha,
            tile_idx_to_expert_idx=expert_idx,
            tile_idx_to_mn_limit=mn_limit,
            token_id_mapping=mapping,
            num_non_exiting_tiles=num_tiles,
            topk=1,
            c_dtype="bfloat16",
            mma_tiler_mn=(128, tile_size),
            cluster_shape_mn=(1, 1),
            enable_pdl=False,
        )
        fin_kw = dict(
            a=a2,
            b=b,
            a_scale=a2_scale,
            b_scale=b_scale,
            alpha=alpha,
            tile_idx_to_expert_idx=expert_idx,
            num_non_exiting_tiles=num_tiles,
            tile_idx_to_mn_limit=mn_limit,
            permuted_idx_to_expanded_idx=mapping,
            token_final_scales=scales,
            a_dtype="float4_e2m1fn",
            b_dtype="float4_e2m1fn",
            mma_tiler_mn=(128, tile_size),
            cluster_shape_mn=(1, 1),
            enable_pdl=False,
            use_fused_finalize=False,
        )
        return gather_kw, fin_kw, fin_map, scales, n, tile_size

    def test_swap_ab_and_finalize_reject_misaligned_and_invalid_routes(self):
        if get_compute_capability(torch.device("cuda")) not in ((10, 0), (10, 3)):
            pytest.skip("Swap-AB requires Blackwell SM100 or SM103")
        from flashinfer.fused_moe.cute_dsl.blackwell.moe_finalize import moe_unpermute
        from flashinfer.fused_moe.cute_dsl.blackwell.moe_swap_ab import (
            launch_finalize_gemm,
            launch_gather_gemm,
        )

        def _misaligned(tensor):
            return torch.empty(
                tensor.numel() + 1, dtype=tensor.dtype, device=tensor.device
            )[1:].view(tensor.shape)

        num_tokens = 8
        gather_kw, fin_kw, fin_map, scales, n, tile_size = self._swap_ab_inputs(
            num_tokens
        )
        # Warm caches first so negative checks exercise the TVM-FFI cache-hit path.
        out_g, _ = launch_gather_gemm(**gather_kw)
        with pytest.raises(ValueError, match="32-byte aligned"):
            launch_gather_gemm(**{**gather_kw, "b": _misaligned(gather_kw["b"])})
        with pytest.raises(ValueError, match="32-byte aligned"):
            launch_gather_gemm(**{**gather_kw, "out": _misaligned(out_g)})
        with pytest.raises(ValueError, match="16-byte aligned"):
            launch_gather_gemm(
                **{**gather_kw, "b_scale": _misaligned(gather_kw["b_scale"])}
            )

        out_f = launch_finalize_gemm(**fin_kw)
        with pytest.raises(ValueError, match="32-byte aligned"):
            launch_finalize_gemm(**{**fin_kw, "out": _misaligned(out_f)})
        bad_mapping = torch.zeros(tile_size + 1, dtype=torch.int32, device="cuda")
        with pytest.raises(ValueError, match="Unsupported split block-scaled GEMM"):
            launch_finalize_gemm(
                **{**fin_kw, "permuted_idx_to_expanded_idx": bad_mapping}
            )

        fin_out = torch.empty((num_tokens, n), dtype=torch.bfloat16, device="cuda")
        moe_unpermute(out_f, fin_out, fin_map, scales, num_tokens, 1)
        with pytest.raises(ValueError, match="16-byte aligned"):
            moe_unpermute(out_f, _misaligned(fin_out), fin_map, scales, num_tokens, 1)

    def test_swap_ab_and_finalize_non_default_stream(self, monkeypatch):
        if get_compute_capability(torch.device("cuda")) not in ((10, 0), (10, 3)):
            pytest.skip("Swap-AB requires Blackwell SM100 or SM103")
        from flashinfer.fused_moe.cute_dsl.blackwell import (
            moe_finalize,
            moe_swap_ab,
        )

        num_tokens = 16
        gather_kw, fin_kw, fin_map, scales, n, _ = self._swap_ab_inputs(
            num_tokens, scale_val=0.75
        )

        def run_all():
            out_g, _ = moe_swap_ab.launch_gather_gemm(**gather_kw)
            out_f = moe_swap_ab.launch_finalize_gemm(**fin_kw)
            fin_out = torch.empty((num_tokens, n), dtype=torch.bfloat16, device="cuda")
            moe_finalize.moe_unpermute(out_f, fin_out, fin_map, scales, num_tokens, 1)
            return out_g, fin_out

        ref_g, ref_fin = run_all()
        torch.cuda.synchronize()

        launched_streams = []

        def _record_stream(fn):
            def _wrapped(*args):
                launched_streams.append(args[-1])
                return fn(*args)

            return _wrapped

        monkeypatch.setattr(
            moe_swap_ab,
            "_blockscaled_kernel_cache",
            {
                key: _record_stream(fn)
                for key, fn in moe_swap_ab._blockscaled_kernel_cache.items()
            },
        )
        monkeypatch.setattr(
            moe_finalize,
            "_kernel_cache",
            {key: _record_stream(fn) for key, fn in moe_finalize._kernel_cache.items()},
        )

        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            s_g, s_fin = run_all()
        stream.synchronize()

        assert launched_streams == [stream.cuda_stream] * 3
        assert torch.equal(s_g[:num_tokens], ref_g[:num_tokens])
        assert torch.equal(s_fin, ref_fin)


@cute_dsl_available
@pytest.mark.parametrize("name", ["x", "x_sf", "token_final_scales"])
def test_w4a4_default_path_rejects_strided_inputs(name):
    """With its defaults (fused finalize, no swap_ab), a w4a4 call refuses a
    row window instead of reading it as a compact matrix, as the other paths
    already do."""
    if not is_sm100_family():
        pytest.skip("Requires the SM100 family")
    from flashinfer import cute_dsl_fused_moe

    num_tokens, hidden_size, intermediate_size, num_experts, top_k = 128, 256, 512, 8, 2
    tensors = create_moe_tensors(
        num_tokens=num_tokens,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_experts=num_experts,
        num_local_experts=num_experts,
        top_k=top_k,
        device="cuda",
        seed=0,
        gated=True,
        use_per_token_activation=False,
    )
    compact = tensors[name].reshape(tensors[name].shape[0], -1)
    wide = torch.zeros(
        (compact.shape[0], compact.shape[1] + 64),
        dtype=compact.dtype,
        device=compact.device,
    )
    wide[:, : compact.shape[1]] = compact
    window = wide[:, : compact.shape[1]].view(tensors[name].shape)
    inputs = {
        key: tensors[key]
        for key in ("x", "x_sf", "token_selected_experts", "token_final_scales")
    }
    inputs[name] = window
    with pytest.raises(ValueError, match="must be contiguous"):
        cute_dsl_fused_moe(
            inputs["x"],
            inputs["x_sf"],
            inputs["token_selected_experts"],
            inputs["token_final_scales"],
            tensors["w1_weight"],
            tensors["w1_weight_sf"],
            tensors["w1_alpha"],
            tensors["fc2_input_scale"],
            tensors["w2_weight"],
            tensors["w2_weight_sf"],
            tensors["w2_alpha"],
            num_experts=num_experts,
            top_k=top_k,
            num_local_experts=num_experts,
            activation_type=ActivationType.Swiglu,
            quant_mode="w4a4",
        )


@cute_dsl_available
@pytest.mark.parametrize("use_fused_finalize", [True, False])
@pytest.mark.parametrize("name", ["x", "token_final_scales"])
def test_w4a16_rejects_strided_inputs(name, use_fused_finalize):
    """A w4a16 call refuses a row window of x or token_final_scales instead of
    reading it as a compact matrix."""
    if not is_sm100_family():
        pytest.skip("Requires the SM100 family")
    from flashinfer import cute_dsl_fused_moe

    num_tokens, hidden_size, intermediate_size, num_experts, top_k = 128, 256, 512, 8, 2
    tensors = create_moe_tensors(
        num_tokens=num_tokens,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_experts=num_experts,
        num_local_experts=num_experts,
        top_k=top_k,
        device="cuda",
        seed=0,
        gated=True,
        use_per_token_activation=False,
    )
    inputs = {
        "x": tensors["x_bf16"],
        "token_final_scales": tensors["token_final_scales"],
    }
    compact = inputs[name]
    wide = torch.zeros(
        (compact.shape[0], compact.shape[1] + 64),
        dtype=compact.dtype,
        device=compact.device,
    )
    wide[:, : compact.shape[1]] = compact
    inputs[name] = wide[:, : compact.shape[1]]
    with pytest.raises(ValueError, match="must be contiguous"):
        cute_dsl_fused_moe(
            inputs["x"],
            None,
            tensors["token_selected_experts"],
            inputs["token_final_scales"],
            tensors["w1_weight"],
            tensors["w1_weight_sf"],
            tensors["w1_alpha"],
            None,
            tensors["w2_weight"],
            tensors["w2_weight_sf"],
            tensors["w2_alpha"],
            num_experts=num_experts,
            top_k=top_k,
            num_local_experts=num_experts,
            use_fused_finalize=use_fused_finalize,
            activation_type=ActivationType.Swiglu,
            quant_mode="w4a16",
        )


# =============================================================================
# Test Class: Tactic-enumeration structural invariants (no GPU required)
# =============================================================================


@cute_dsl_available
class TestTacticEnumeration:
    """Structural invariants for the tactic-enumeration helpers in
    flashinfer.fused_moe.cute_dsl.tuner.

    These tests run without a GPU. They exercise the enumeration
    functions directly to enforce invariants that the end-to-end
    accuracy tests can fail to detect when a tile size is gated out of
    ALL_BLACKWELL_MOE_TACTICS as a workaround.

    The MoE pipeline runs gemm1 (gather + SwiGLU) followed by gemm2
    (finalize fusion) back-to-back on the same padded token sequence.
    For the layouts to match, gemm1 and gemm2 must share the same
    mma_tiler M dimension and the same cluster_shape M dimension.
    """

    def test_w4a8_retains_mixed_finalize_tactics(self):
        from flashinfer.fused_moe.cute_dsl.tuner import (
            canonicalize_w4a8_tactic,
            get_w4a8_moe_valid_tactics,
        )

        tactics = get_w4a8_moe_valid_tactics()
        assert len(tactics) == 48
        assert {gemm1[0][1] for _, gemm1, _ in tactics} == {128, 192, 256}
        assert {gemm2[0][1] for _, _, gemm2 in tactics} == {64, 128, 192, 256}
        assert canonicalize_w4a8_tactic(list(tactics[0])) == tactics[0]
        with pytest.raises(ValueError, match="unsupported W4A8 MoE tactic"):
            canonicalize_w4a8_tactic(
                (128, ((128, 128), (1, 1), False), ((128, 96), (1, 1), False))
            )

    @pytest.mark.parametrize("tile_size", [128, 256])
    def test_gemm1_tactics_match_tile_size(self, tile_size):
        """Every gemm1 tactic must have mma_tiler[0] == tile_size and
        cluster_shape[0] == tile_size // 128 (1-CTA at tile=128, 2-CTA
        at tile=256)."""
        from flashinfer.fused_moe.cute_dsl.tuner import (
            get_blackwell_gemm1_valid_tactics,
        )

        tactics = get_blackwell_gemm1_valid_tactics(tile_size)
        assert len(tactics) > 0, f"no gemm1 tactics returned at tile_size={tile_size}"
        expected_cluster_m = tile_size // 128
        for mma_tiler_mn, cluster_shape_mn, _ in tactics:
            assert mma_tiler_mn[0] == tile_size, (
                f"gemm1 mma_tiler[0]={mma_tiler_mn[0]} does not match "
                f"tile_size={tile_size}; tactic={(mma_tiler_mn, cluster_shape_mn)}"
            )
            assert cluster_shape_mn[0] == expected_cluster_m, (
                f"gemm1 cluster_shape[0]={cluster_shape_mn[0]} does not "
                f"match tile_size//128={expected_cluster_m}; "
                f"tactic={(mma_tiler_mn, cluster_shape_mn)}"
            )

    @pytest.mark.parametrize("tile_size", [128, 256])
    def test_gemm2_tactics_match_tile_size(self, tile_size):
        """Every gemm2 tactic must have mma_tiler[0] == tile_size and
        cluster_shape[0] == tile_size // 128. The finalize kernel
        consumes the upstream gemm1 output layout — a 1-CTA gemm2
        tactic at tile_size=256 cannot consume a 2-CTA gemm1 output
        and produces incorrect results (regression for #3067)."""
        from flashinfer.fused_moe.cute_dsl.tuner import (
            get_blackwell_gemm2_valid_tactics,
        )

        tactics = get_blackwell_gemm2_valid_tactics(tile_size)
        assert len(tactics) > 0, f"no gemm2 tactics returned at tile_size={tile_size}"
        expected_cluster_m = tile_size // 128
        for mma_tiler_mn, cluster_shape_mn, *_ in tactics:
            assert mma_tiler_mn[0] == tile_size, (
                f"gemm2 mma_tiler[0]={mma_tiler_mn[0]} does not match "
                f"tile_size={tile_size}; tactic={(mma_tiler_mn, cluster_shape_mn)}"
            )
            assert cluster_shape_mn[0] == expected_cluster_m, (
                f"gemm2 cluster_shape[0]={cluster_shape_mn[0]} does not "
                f"match tile_size//128={expected_cluster_m}; "
                f"tactic={(mma_tiler_mn, cluster_shape_mn)}"
            )

    def test_all_moe_tactics_pair_gemm1_and_gemm2_consistently(self):
        """Every (tile_size, gemm1_tactic, gemm2_tactic) tuple in
        ALL_BLACKWELL_MOE_TACTICS must have gemm1 and gemm2 share both
        mma_tiler[0] and cluster_shape[0] (the M dimensions). This
        catches a class of bug where the product loop in
        get_moe_valid_tactics accidentally pairs incompatible
        gemm1/gemm2 tactics, even if each individual enumeration is
        internally consistent."""
        from flashinfer.fused_moe.cute_dsl.tuner import ALL_BLACKWELL_MOE_TACTICS

        assert len(ALL_BLACKWELL_MOE_TACTICS) > 0
        for tile_size, gemm1_tactic, gemm2_tactic in ALL_BLACKWELL_MOE_TACTICS:
            gemm1_mma_m = gemm1_tactic[0][0]
            gemm1_cluster_m = gemm1_tactic[1][0]
            gemm2_mma_m = gemm2_tactic[0][0]
            gemm2_cluster_m = gemm2_tactic[1][0]
            assert gemm1_mma_m == gemm2_mma_m == tile_size, (
                f"gemm1/gemm2 mma_m mismatch in ALL_BLACKWELL_MOE_TACTICS at "
                f"tile_size={tile_size}: gemm1_mma_m={gemm1_mma_m}, "
                f"gemm2_mma_m={gemm2_mma_m}"
            )
            assert gemm1_cluster_m == gemm2_cluster_m == tile_size // 128, (
                f"gemm1/gemm2 cluster_m mismatch in ALL_BLACKWELL_MOE_TACTICS at "
                f"tile_size={tile_size}: gemm1_cluster_m={gemm1_cluster_m}, "
                f"gemm2_cluster_m={gemm2_cluster_m}"
            )

    def test_w4a16_tactic_enumeration_invariants(self):
        from flashinfer.fused_moe.cute_dsl.blackwell.moe_w4a16 import (
            DEFAULT_W4A16_MOE_TACTIC,
        )
        from flashinfer.fused_moe.cute_dsl.tuner import W4A16_MOE_TACTICS

        assert len(W4A16_MOE_TACTICS) == len(set(W4A16_MOE_TACTICS))
        assert DEFAULT_W4A16_MOE_TACTIC in W4A16_MOE_TACTICS

        valid_topologies = {
            (128, (1, 1)),
            (128, (2, 1)),
            (256, (2, 1)),
        }
        for gemm1_tactic, gemm2_tactic in W4A16_MOE_TACTICS:
            assert gemm1_tactic[0][1] == gemm2_tactic[0][1]
            for mma_tiler, cluster_shape, _ in (
                gemm1_tactic,
                gemm2_tactic,
            ):
                mma_m, route_tile, mma_k = mma_tiler
                assert (mma_m, cluster_shape) in valid_topologies
                assert mma_k % 16 == 0
                if route_tile < 16:
                    assert mma_m == 128
                elif route_tile == 192:
                    assert mma_m == 256


# =============================================================================
# Test Class: CuteDslMoEInputsHelper.inputs_pre_hook layout contract
# (no GPU required)
# =============================================================================


@cute_dsl_available
class TestInputsHelperContract:
    """Structural invariants for ``CuteDslMoEInputsHelper.inputs_pre_hook``.

    Tests run without a GPU. They exercise the cross-file contract that
    the hook's unpacking pattern (``x, x_sf, tse, *rest = inputs``) must
    match the input list layout produced by ``CuteDslMoEWrapper.run`` so
    that autotune profile inputs are not silently corrupted by a
    refactor that reorders the wrapper's inputs list.
    """

    def _build_synthetic_inputs(
        self,
        num_tokens: int,
        num_local_experts: int,
        use_per_token_activation: bool = False,
    ):
        """Mirror ``CuteDslMoEWrapper.run``'s inputs-list layout with
        small-but-shape-faithful tensors so the test runs in <1s on CPU."""
        n = num_tokens
        # Small dimensions for fast CPU allocation; sizes only matter for
        # shape checks, not numerical results.
        hidden = 128
        intermediate = 64
        top_k = 8
        sf_vec = 16
        inputs = [
            torch.zeros(n, hidden // 2, dtype=torch.uint8),  # 0: x
            torch.zeros(n, hidden // sf_vec, dtype=torch.uint8),  # 1: x_sf
            torch.zeros(n, top_k, dtype=torch.int32),  # 2: token_selected_experts
            torch.zeros(n, top_k, dtype=torch.float32),  # 3: token_final_scales
            torch.zeros(
                num_local_experts, 2 * intermediate, hidden // 2, dtype=torch.uint8
            ),  # 4: w1_weight
            torch.zeros(
                num_local_experts, 2 * intermediate, hidden // sf_vec, dtype=torch.uint8
            ),  # 5: w1_weight_sf
            torch.zeros(num_local_experts, dtype=torch.float32),  # 6: w1_alpha
            torch.zeros(num_local_experts, dtype=torch.float32),  # 7: fc2_input_scale
            torch.zeros(
                num_local_experts, hidden, intermediate // 2, dtype=torch.uint8
            ),  # 8: w2_weight
            torch.zeros(
                num_local_experts, hidden, intermediate // sf_vec, dtype=torch.uint8
            ),  # 9: w2_weight_sf
            torch.zeros(num_local_experts, dtype=torch.float32),  # 10: w2_alpha
        ]
        if use_per_token_activation:
            inputs.append(torch.ones(n, dtype=torch.float32))  # per_token_scale
        inputs.append(torch.zeros(n, hidden, dtype=torch.bfloat16))  # moe_output
        return inputs

    @pytest.mark.parametrize("use_per_token_activation", [False, True])
    def test_hook_replaces_input_2_and_passes_through_rest(
        self, use_per_token_activation: bool
    ):
        """``inputs_pre_hook`` must replace ``inputs[2]``
        (token_selected_experts) and pass through every other input
        unchanged. Pins the contract with ``CuteDslMoEWrapper.run`` —
        if someone reorders the inputs list (e.g. moves x_sf or a
        weight tensor) without updating the helper's unpacking, the
        autotune profile silently corrupts a different tensor."""
        from flashinfer.fused_moe.cute_dsl._inputs_helper import (
            CuteDslMoEInputsHelper,
        )

        num_local_experts = 16
        helper = CuteDslMoEInputsHelper(
            num_experts=256,
            top_k=8,
            num_local_experts=num_local_experts,
            local_expert_offset=0,
        )

        inputs = self._build_synthetic_inputs(
            num_tokens=64,
            num_local_experts=num_local_experts,
            use_per_token_activation=use_per_token_activation,
        )
        original_tse = inputs[2]

        output = helper.inputs_pre_hook(inputs)

        expected_len = 13 if use_per_token_activation else 12
        assert len(output) == expected_len, (
            f"Expected {expected_len} outputs, got {len(output)}"
        )
        # Index 2 must be replaced (different object identity), with
        # the same shape and dtype.
        assert output[2] is not original_tse, (
            "inputs[2] (token_selected_experts) must be REPLACED by the hook, "
            "not passed through. Hook implementation in _inputs_helper.py "
            "must build a fresh tensor for input #2."
        )
        assert output[2].shape == original_tse.shape, (
            f"Replaced tse has shape {output[2].shape}, expected {original_tse.shape}"
        )
        assert output[2].dtype == original_tse.dtype, (
            f"Replaced tse has dtype {output[2].dtype}, expected {original_tse.dtype}"
        )
        # Every other input MUST pass through with object identity preserved.
        # If this breaks, the hook is mutating something it shouldn't, OR the
        # wrapper's inputs-list ordering has drifted from the hook's unpacking.
        for i in range(len(inputs)):
            if i == 2:
                continue
            assert output[i] is inputs[i], (
                f"inputs[{i}] must pass through the hook unchanged (object identity). "
                f"This typically indicates the inputs-list ordering in "
                f"CuteDslMoEWrapper.run has drifted from the hook's unpacking pattern "
                f"in CuteDslMoEInputsHelper.inputs_pre_hook."
            )

    def test_hook_is_deterministic_across_helper_instances(self):
        """Two ``CuteDslMoEInputsHelper`` instances with the same seed
        must produce tensor-equal replacement ``token_selected_experts``
        for the same input. This is the core determinism property the
        helper provides — cross-process autotune-pick variance is
        eliminated only if seeded sampling is deterministic."""
        from flashinfer.fused_moe.cute_dsl._inputs_helper import (
            CuteDslMoEInputsHelper,
        )

        helper_a = CuteDslMoEInputsHelper(
            num_experts=256, top_k=8, num_local_experts=16, local_expert_offset=0
        )
        helper_b = CuteDslMoEInputsHelper(
            num_experts=256, top_k=8, num_local_experts=16, local_expert_offset=0
        )

        inputs_a = self._build_synthetic_inputs(num_tokens=64, num_local_experts=16)
        inputs_b = self._build_synthetic_inputs(num_tokens=64, num_local_experts=16)

        out_a = helper_a.inputs_pre_hook(inputs_a)
        out_b = helper_b.inputs_pre_hook(inputs_b)

        assert torch.equal(out_a[2], out_b[2]), (
            "Two helpers with the same seed produced different "
            "token_selected_experts tensors. The seeded private "
            "generator in "
            "generate_token_selected_experts is broken."
        )


# =============================================================================
# Test: routing PDL forwarding (no GPU required)
# =============================================================================


@cute_dsl_available
@pytest.mark.parametrize("enable_pdl", [False, True], ids=["pdl-off", "pdl-on"])
def test_moe_core_forwards_enable_pdl(monkeypatch, enable_pdl):
    from flashinfer.fused_moe.cute_dsl import fused_moe

    class RoutingReached(Exception):
        pass

    def check_routing_pdl(**kwargs):
        assert kwargs["enable_pdl"] is enable_pdl
        # Stop before routing or GEMM kernels execute; only test flag forwarding.
        raise RoutingReached

    monkeypatch.setattr(fused_moe, "moe_sort", check_routing_pdl)

    with pytest.raises(RoutingReached):
        fused_moe._moe_core_impl(
            x=torch.empty((2, 8), dtype=torch.uint8),
            x_sf=torch.empty((2, 1), dtype=torch.uint8),
            token_selected_experts=torch.zeros((2, 1), dtype=torch.int32),
            token_final_scales=torch.ones((2, 1), dtype=torch.float32),
            w1_weight=torch.empty((1, 32, 8), dtype=torch.uint8),
            w1_weight_sf=torch.empty((1, 32, 1), dtype=torch.uint8),
            w1_alpha=torch.ones(1, dtype=torch.float32),
            fc2_input_scale=torch.ones(1, dtype=torch.float32),
            w2_weight=torch.empty((1, 16, 8), dtype=torch.uint8),
            w2_weight_sf=torch.empty((1, 16, 1), dtype=torch.uint8),
            w2_alpha=torch.ones(1, dtype=torch.float32),
            num_experts=1,
            top_k=1,
            num_local_experts=1,
            use_async_memset=False,
            enable_pdl=enable_pdl,
        )


# =============================================================================
# Test Class: autotune replay stream contract (no GPU required)
# =============================================================================


@cute_dsl_available
class TestAutotuneReplayMemsetContract:
    @pytest.mark.parametrize("api", ["functional", "wrapper"])
    @pytest.mark.parametrize("is_tuning_mode", [False, True])
    @pytest.mark.parametrize("quant_mode", ["w4a4", "w4a16"])
    def test_selected_tactic_memset_stream_contract(
        self, monkeypatch, api, is_tuning_mode, quant_mode
    ):
        from flashinfer.fused_moe.cute_dsl import fused_moe

        # CPU-only contract test (see class header): stub out the functional
        # API's arch guard, which otherwise calls torch.cuda.get_device_capability()
        # on the CPU input tensors and raises "Expected a cuda device, but got: cpu".
        monkeypatch.setattr(
            fused_moe, "_require_cute_dsl_arch_for", lambda *a, **k: None
        )

        calls = []

        class RecordingRunner:
            def __init__(self, *args, **kwargs):
                self.tuning_config = object()

            def __call__(self, inputs, **kwargs):
                calls.append(kwargs)
                return inputs[-1]

        class StubTuner:
            def __init__(self):
                self.is_tuning_mode = is_tuning_mode

            def choose_one(self, custom_op, runners, tuning_config, inputs, **kwargs):
                assert "use_async_memset" not in kwargs
                return runners[0], ("selected",)

        monkeypatch.setattr(
            fused_moe.AutoTuner, "get", staticmethod(lambda: StubTuner())
        )
        monkeypatch.setattr(
            fused_moe,
            "_require_cute_dsl_arch_for",
            lambda *_args, **_kwargs: None,
        )

        tensors = {
            "x": torch.empty((2, 8), dtype=torch.uint8),
            "x_sf": torch.empty((2, 1), dtype=torch.uint8),
            "token_selected_experts": torch.zeros((2, 1), dtype=torch.int32),
            "token_final_scales": torch.ones((2, 1), dtype=torch.float32),
            "w1_weight": torch.empty((1, 32, 8), dtype=torch.uint8),
            "w1_weight_sf": torch.empty((1, 32, 1), dtype=torch.uint8),
            "w1_alpha": torch.ones(1, dtype=torch.float32),
            "fc2_input_scale": torch.ones(1, dtype=torch.float32),
            "w2_weight": torch.empty((1, 16, 8), dtype=torch.uint8),
            "w2_weight_sf": torch.empty((1, 16, 1), dtype=torch.uint8),
            "w2_alpha": torch.ones(1, dtype=torch.float32),
        }
        if quant_mode == "w4a16":
            tensors["x"] = torch.empty((2, 16), dtype=torch.bfloat16)
            tensors["x_sf"] = None
            tensors["fc2_input_scale"] = None

        if api == "functional":
            runner_name = (
                "CuteDslFusedMoERunner"
                if quant_mode == "w4a4"
                else "CuteDslFusedMoEW4A16Runner"
            )
            monkeypatch.setattr(fused_moe, runner_name, RecordingRunner)
            result = fused_moe.cute_dsl_fused_moe(
                **tensors,
                num_experts=1,
                top_k=1,
                quant_mode=quant_mode,
            )
        else:
            wrapper = fused_moe.CuteDslMoEWrapper(
                num_experts=1,
                top_k=1,
                hidden_size=16,
                intermediate_size=16,
                use_cuda_graph=False,
                quant_mode=quant_mode,
            )
            if quant_mode == "w4a4":
                wrapper._runner = RecordingRunner()
                wrapper._per_token_runner = RecordingRunner()
            else:
                wrapper._w4a16_runner = RecordingRunner()
            result = wrapper.run(**tensors)

        assert result.shape == (2, 16)
        if quant_mode == "w4a4":
            assert calls[-1]["use_async_memset"] is not is_tuning_mode
        else:
            assert "use_async_memset" not in calls[-1]


# =============================================================================
# Test Class: get_max_num_tiles / get_max_num_permuted_tokens (no GPU required)
# =============================================================================


@cute_dsl_available
class TestGetMaxNumTiles:
    """Worst-case upper-bound tests for
    ``flashinfer.fused_moe.cute_dsl.moe_utils.get_max_num_tiles``.

    The function must return the tight upper bound on
    ``sum_e ceil(K_e / tile_size)``, where ``K_e`` is the per-local-expert
    token count and ``sum_e K_e = num_tokens * top_k``. The moe_sort
    routing kernel writes exactly that many entries to the
    ``tile_idx_to_expert_idx`` and ``tile_idx_to_mn_limit`` buffers (see
    ``include/flashinfer/trtllm/fused_moe/RoutingKernel.cuh``,
    ``ExclusiveSum`` of ``ceil(count[e] / tile_size)``). An under-tight
    bound would buffer-overflow at runtime; an over-loose bound wastes
    memory and slows autotune profiling.
    """

    @staticmethod
    def _trtllm_compact_formula(
        num_tokens: int, top_k: int, num_local_experts: int, tile_size: int
    ) -> int:
        """Reference implementation matching TRT-LLM's compact form
        in ``tensorrt_llm/_torch/custom_ops/cute_dsl_custom_ops.py``."""
        num_expanded_tokens = num_tokens * top_k
        if num_expanded_tokens <= num_local_experts:
            return num_expanded_tokens
        return (num_expanded_tokens + (tile_size - 1) * num_local_experts) // tile_size

    @staticmethod
    def _worst_case_actual_tile_count(
        num_tokens: int, top_k: int, num_local_experts: int, tile_size: int
    ) -> int:
        """Construct the worst-case routing distribution (one expert
        receives ``E - L + 1`` tokens, the others each receive 1 token)
        and compute the actual ``sum_e ceil(K_e / tile_size)``. This is
        the value the moe_sort kernel writes to ``num_non_exiting_tiles``
        in the worst case."""
        num_expanded_tokens = num_tokens * top_k
        L = num_local_experts
        T = tile_size
        if num_expanded_tokens <= L:
            return num_expanded_tokens
        per_expert = [1] * (L - 1) + [num_expanded_tokens - (L - 1)]
        assert sum(per_expert) == num_expanded_tokens
        return sum((k + T - 1) // T for k in per_expert)

    # DeepSeek-V3-style production shapes: num_experts=256, top_k=8,
    # num_tokens=16384 (prefill) — full EP × tile_size matrix.
    # EP=1 → num_local_experts=256, EP=8 → 32, EP=16 → 16, EP=32 → 8.
    _DEEPSEEK_V3_SHAPES = [
        pytest.param(16384, 8, 256, 128, id="dsv3-ep1-tile128"),
        pytest.param(16384, 8, 256, 256, id="dsv3-ep1-tile256"),
        pytest.param(16384, 8, 32, 128, id="dsv3-ep8-tile128"),
        pytest.param(16384, 8, 32, 256, id="dsv3-ep8-tile256"),
        pytest.param(16384, 8, 16, 128, id="dsv3-ep16-tile128"),
        pytest.param(16384, 8, 16, 256, id="dsv3-ep16-tile256"),
        pytest.param(16384, 8, 8, 128, id="dsv3-ep32-tile128"),
        pytest.param(16384, 8, 8, 256, id="dsv3-ep32-tile256"),
    ]

    # Generic MoE shapes covering diverse model configurations, so the
    # formula is exercised across model families (not only DeepSeek-V3).
    # Each entry is shaped (num_tokens, top_k, num_local_experts, tile_size).
    _GENERIC_MOE_SHAPES = [
        # Small MoEs: (num_experts=8, top_k=2)-style — Mixtral-8x7B family.
        pytest.param(4096, 2, 8, 128, id="generic-mixtral-style-ep1-tile128"),
        pytest.param(4096, 2, 8, 256, id="generic-mixtral-style-ep1-tile256"),
        # Mid-size MoEs: (num_experts=16, top_k=4)-style — DBRX family.
        pytest.param(4096, 4, 16, 128, id="generic-dbrx-style-ep1-tile128"),
        pytest.param(4096, 4, 16, 256, id="generic-dbrx-style-ep1-tile256"),
        pytest.param(2048, 4, 4, 128, id="generic-dbrx-style-ep4-tile128"),
        # Mid-large MoEs: (num_experts=64, top_k=6)-style.
        pytest.param(8192, 6, 64, 128, id="generic-64expert-ep1-tile128"),
        pytest.param(8192, 6, 8, 128, id="generic-64expert-ep8-tile128"),
        pytest.param(8192, 6, 8, 256, id="generic-64expert-ep8-tile256"),
        # Large MoEs with high top_k beyond DeepSeek-V3's 8 — guards
        # against future top_k regimes.
        pytest.param(4096, 16, 32, 128, id="generic-topk16-ep4-tile128"),
        pytest.param(4096, 16, 32, 256, id="generic-topk16-ep4-tile256"),
    ]

    # Edge cases: boundary values and divisibility cases that have
    # historically tripped off-by-one logic. Independent of any specific
    # model.
    _EDGE_CASE_SHAPES = [
        # num_expanded == num_local_experts (early-return boundary).
        pytest.param(4, 8, 32, 128, id="edge-expanded-equals-local"),
        # num_expanded just past num_local_experts — first non-trivial
        # branch path.
        pytest.param(5, 8, 32, 128, id="edge-expanded-just-past-local"),
        # (E - L) exactly divisible by tile_size — historically the
        # off-by-one case.
        pytest.param(20, 8, 32, 128, id="edge-remainder-zero"),
        # (E - L) one short of divisibility.
        pytest.param(19, 8, 32, 128, id="edge-remainder-near-zero"),
        # Smallest meaningful: num_tokens=1.
        pytest.param(1, 8, 32, 128, id="edge-num-tokens-1"),
        # Smallest meaningful: top_k=1.
        pytest.param(128, 1, 8, 128, id="edge-top-k-1"),
    ]

    @pytest.mark.parametrize(
        "num_tokens,top_k,num_local_experts,tile_size",
        _DEEPSEEK_V3_SHAPES + _GENERIC_MOE_SHAPES + _EDGE_CASE_SHAPES,
    )
    def test_matches_trtllm_compact_formula(
        self,
        num_tokens: int,
        top_k: int,
        num_local_experts: int,
        tile_size: int,
    ) -> None:
        """Pin ``get_max_num_tiles`` to TRT-LLM's compact closed-form
        across diverse MoE shape configurations.

        Coverage:
        - DeepSeek-V3 production shapes at every supported EP partition
          (EP=1, 8, 16, 32) × every tile_size (128, 256).
        - Generic MoE shapes representing other model families (small,
          medium, large; varied top_k and EP partitions).
        - Edge cases (boundary values, divisibility cases).
        """
        from flashinfer.fused_moe.cute_dsl.moe_utils import get_max_num_tiles

        actual = get_max_num_tiles(num_tokens, top_k, num_local_experts, tile_size)
        expected = self._trtllm_compact_formula(
            num_tokens, top_k, num_local_experts, tile_size
        )
        assert actual == expected, (
            f"get_max_num_tiles({num_tokens=}, {top_k=}, {num_local_experts=}, "
            f"{tile_size=}) returned {actual}; TRT-LLM compact formula "
            f"returns {expected}. A discrepancy may indicate drift away "
            f"from the upstream formula or an off-by-one in floor/ceil division."
        )

    @pytest.mark.parametrize(
        "num_tokens,top_k,num_local_experts,tile_size",
        _DEEPSEEK_V3_SHAPES + _GENERIC_MOE_SHAPES + _EDGE_CASE_SHAPES,
    )
    def test_worst_case_construction_is_tight(
        self,
        num_tokens: int,
        top_k: int,
        num_local_experts: int,
        tile_size: int,
    ) -> None:
        """The bound must equal the actual tile count produced by the
        worst-case routing distribution. If ``get_max_num_tiles`` exceeds
        the worst case, buffers are over-allocated; if it falls short,
        runtime will buffer-overflow."""
        from flashinfer.fused_moe.cute_dsl.moe_utils import get_max_num_tiles

        bound = get_max_num_tiles(num_tokens, top_k, num_local_experts, tile_size)
        worst_case = self._worst_case_actual_tile_count(
            num_tokens, top_k, num_local_experts, tile_size
        )
        assert bound == worst_case, (
            f"get_max_num_tiles({num_tokens=}, {top_k=}, {num_local_experts=}, "
            f"{tile_size=}) returned {bound}; worst-case routing "
            f"(one expert gets E - L + 1 tokens, others get 1) actually "
            f"produces {worst_case}. Mismatch implies the formula is "
            f"either over- or under-allocating."
        )

    def test_zero_tokens(self) -> None:
        """Zero tokens => zero tiles."""
        from flashinfer.fused_moe.cute_dsl.moe_utils import get_max_num_tiles

        assert get_max_num_tiles(0, 8, 32, 128) == 0
        assert get_max_num_tiles(0, 8, 32, 256) == 0

    def test_below_or_at_local_experts_threshold(self) -> None:
        """When ``num_expanded <= num_local_experts``, every token can
        go to a distinct expert and each contributes 1 fully-padded
        tile. Output equals num_expanded."""
        from flashinfer.fused_moe.cute_dsl.moe_utils import get_max_num_tiles

        assert get_max_num_tiles(2, 8, 32, 128) == 16  # E = 16 < L = 32
        assert get_max_num_tiles(4, 8, 32, 128) == 32  # E = 32 == L
        assert get_max_num_tiles(2, 8, 32, 256) == 16  # tile_size irrelevant here

    @pytest.mark.parametrize(
        "top_k,num_local_experts,tile_size",
        [
            # DeepSeek-V3 (num_experts=256, top_k=8) at every EP partition.
            pytest.param(8, 256, 128, id="dsv3-ep1-tile128"),
            pytest.param(8, 256, 256, id="dsv3-ep1-tile256"),
            pytest.param(8, 32, 128, id="dsv3-ep8-tile128"),
            pytest.param(8, 32, 256, id="dsv3-ep8-tile256"),
            pytest.param(8, 16, 128, id="dsv3-ep16-tile128"),
            pytest.param(8, 16, 256, id="dsv3-ep16-tile256"),
            pytest.param(8, 8, 128, id="dsv3-ep32-tile128"),
            pytest.param(8, 8, 256, id="dsv3-ep32-tile256"),
            # Generic shapes representing other model families.
            pytest.param(2, 8, 128, id="generic-mixtral-style"),
            pytest.param(4, 16, 128, id="generic-dbrx-style"),
            pytest.param(16, 32, 256, id="generic-topk16"),
        ],
    )
    def test_monotonic_in_num_tokens(
        self, top_k: int, num_local_experts: int, tile_size: int
    ) -> None:
        """Increasing ``num_tokens`` must never decrease the tile count,
        across the same DeepSeek-V3 EP × tile_size matrix and the
        same generic-model shapes covered by the formula tests above.
        Catches sign errors / off-by-one in future refactors."""
        from flashinfer.fused_moe.cute_dsl.moe_utils import get_max_num_tiles

        prev = -1
        for n in [1, 16, 256, 1024, 16384]:
            cur = get_max_num_tiles(n, top_k, num_local_experts, tile_size)
            assert cur >= prev, (
                f"non-monotonic at num_tokens={n}, top_k={top_k}, "
                f"num_local_experts={num_local_experts}, "
                f"tile_size={tile_size}: prev={prev}, cur={cur}"
            )
            prev = cur


@cute_dsl_available
class TestGetMaxNumPermutedTokens:
    """Tests for ``get_max_num_permuted_tokens``, which is defined as
    ``get_max_num_tiles * tile_size``."""

    @pytest.mark.parametrize(
        "num_tokens,top_k,num_local_experts,tile_size",
        TestGetMaxNumTiles._DEEPSEEK_V3_SHAPES
        + TestGetMaxNumTiles._GENERIC_MOE_SHAPES
        + TestGetMaxNumTiles._EDGE_CASE_SHAPES,
    )
    def test_consistent_with_get_max_num_tiles(
        self,
        num_tokens: int,
        top_k: int,
        num_local_experts: int,
        tile_size: int,
    ) -> None:
        """Result must equal ``get_max_num_tiles * tile_size`` exactly,
        across the same DeepSeek-V3, generic-model, and edge-case shape
        coverage as :class:`TestGetMaxNumTiles`."""
        from flashinfer.fused_moe.cute_dsl.moe_utils import (
            get_max_num_permuted_tokens,
            get_max_num_tiles,
        )

        permuted = get_max_num_permuted_tokens(
            num_tokens, top_k, num_local_experts, tile_size
        )
        tiles = get_max_num_tiles(num_tokens, top_k, num_local_experts, tile_size)
        assert permuted == tiles * tile_size


# =============================================================================
# Test Class: Autotuner bucket configuration (no GPU required)
# =============================================================================


@pytest.fixture(scope="module")
def bucket_spec():
    """The first ``DynamicTensorSpec`` of a default-configured
    ``CuteDslFusedMoERunner`` — the spec that owns the
    ``gen_tuning_buckets`` / ``map_to_tuning_buckets`` callables under
    test. Module-scoped: the runner is stateless for these checks.
    """
    from flashinfer.fused_moe.cute_dsl.tuner import (
        CuteDslFusedMoERunner,
    )

    runner = CuteDslFusedMoERunner(
        forward_impl=lambda *a, **k: None,
        num_experts=256,
        top_k=8,
        num_local_experts=256,
    )
    return runner.tuning_config.dynamic_tensor_specs[0]


@cute_dsl_available
class TestAutotunerBucketConfig:
    """Structural tests for the ``gen_tuning_buckets`` /
    ``map_to_tuning_buckets`` configuration on
    ``CuteDslFusedMoERunner.tuning_config``.

    These tests run without a GPU. They guard against bucket-config
    forms that bake a hardcoded cap into the autotuner's input-dim
    bucket logic. A capped form silently clamps the autotune to a
    fixed shape — at runtime any token count larger than the cap
    maps to the smaller cached bucket and uses a tactic profiled at
    the wrong workload size.

    The correct form passes the bucket generators as bare callables;
    the autotuner invokes them with the actual input dim at autotune
    time so the bucket set adapts to the workload.
    """

    def test_gen_tuning_buckets_is_callable_not_static_tuple(self, bucket_spec):
        """``gen_tuning_buckets`` must be a callable that adapts to the
        actual input dim at autotune time — not a pre-computed
        tuple/sequence that bakes in a hardcoded cap.
        """
        assert callable(bucket_spec.gen_tuning_buckets), (
            f"gen_tuning_buckets must be a callable that adapts to the "
            f"runtime input dim — got "
            f"{type(bucket_spec.gen_tuning_buckets).__name__}. A "
            f"pre-computed sequence (e.g., a tuple) likely indicates a "
            f"bucket set with a hardcoded cap; pass the bare function "
            f"reference instead."
        )

    def test_gen_tuning_buckets_responds_to_input_dim(self, bucket_spec):
        """Calling ``gen_tuning_buckets`` with successively larger input
        dims must produce bucket sets whose maximum grows with the
        input. A capped form would produce identical (capped) bucket
        sets regardless of input.
        """
        small = bucket_spec.gen_tuning_buckets(8192)
        medium = bucket_spec.gen_tuning_buckets(16384)
        large = bucket_spec.gen_tuning_buckets(32768)
        assert max(small) >= 8192, (
            f"gen_tuning_buckets(8192) max should reach 8192; got {max(small)}"
        )
        assert max(medium) >= 16384, (
            f"gen_tuning_buckets(16384) max should reach 16384; "
            f"got {max(medium)}. Likely a hardcoded cap below 16384."
        )
        assert max(large) >= 32768, (
            f"gen_tuning_buckets(32768) max should reach 32768; "
            f"got {max(large)}. Likely a hardcoded cap below 32768."
        )
        assert max(medium) > max(small), (
            f"larger input dim should produce larger bucket max, but "
            f"max(buckets@8192)={max(small)} >= "
            f"max(buckets@16384)={max(medium)} — likely a hardcoded cap."
        )

    @pytest.mark.parametrize("x", [16384, 32768, 65536])
    def test_map_to_tuning_buckets_responds_to_large_input(self, bucket_spec, x: int):
        """``map_to_tuning_buckets(x)`` for large x must return a value
        that scales with x, not collapse to a smaller constant. A
        capped form would silently return the cap value for any input
        above it.
        """
        result = bucket_spec.map_to_tuning_buckets(x)
        assert result >= x, (
            f"map_to_tuning_buckets({x}) = {result}; expected >= {x}. "
            f"Likely a hardcoded cap below {x}."
        )

    @pytest.mark.parametrize("x", [1, 2, 4, 8, 16, 32, 64, 128, 256])
    def test_map_to_tuning_buckets_matches_trtllm_at_small_powers_of_2(
        self, bucket_spec, x: int
    ):
        """At power-of-2 inputs in the small-N regime (≤ 256), fi's
        ``map_to_tuning_buckets(x)`` must equal ``x`` — matching
        TRT-LLM's ``last_positive_power_of_2(x)`` behavior. Locks in
        the fi/trt-llm parity that IS achievable in this regime.
        """
        from flashinfer.utils import last_positive_power_of_2

        result = bucket_spec.map_to_tuning_buckets(x)
        assert result == x == last_positive_power_of_2(x), (
            f"At x={x} (power of 2 in small-N regime), fi's "
            f"map_to_tuning_buckets should equal x and equal "
            f"last_positive_power_of_2(x) (TRT-LLM's pattern). Got "
            f"fi={result}, expected {x}."
        )

    def test_map_to_tuning_buckets_is_monotonic(self, bucket_spec):
        """``map_to_tuning_buckets`` must be monotonically non-decreasing
        in its input — a property TRT-LLM's mapper also satisfies.
        Catches a regression that would introduce non-monotonic
        bucket-mapping behavior.
        """
        test_xs = [
            1,
            2,
            8,
            100,
            256,
            257,
            512,
            768,
            1024,
            2048,
            2049,
            4096,
            4097,
            8192,
            16384,
            32768,
            65536,
        ]
        results = [bucket_spec.map_to_tuning_buckets(x) for x in test_xs]
        for prev_x, prev_y, curr_x, curr_y in zip(
            test_xs, results, test_xs[1:], results[1:], strict=False
        ):
            assert prev_y <= curr_y, (
                f"map_to_tuning_buckets must be monotonically "
                f"non-decreasing; got map({prev_x})={prev_y} > "
                f"map({curr_x})={curr_y}. Full mapping at probe "
                f"points: {list(zip(test_xs, results, strict=False))}."
            )

    @pytest.mark.parametrize("max_n", [256, 4096, 16384])
    def test_gen_tuning_buckets_covers_trtllm_power_of_2_points(
        self, bucket_spec, max_n: int
    ):
        """fi's bucket set must be a superset of TRT-LLM's power-of-2
        bucket set at every input dim tested, so the autotuner has at
        least the same coarse-grained coverage as TRT-LLM at every
        power-of-2 boundary up to the input dim.
        """
        from flashinfer.utils import last_positive_power_of_2

        fi_buckets = set(bucket_spec.gen_tuning_buckets(max_n))
        # Mirror TRT-LLM's get_last_power_of_2_num_tokens_buckets:
        # powers of 2 from 1 up to last_positive_power_of_2(max_n).
        trtllm_top = last_positive_power_of_2(max_n)
        trtllm_buckets = {1 << i for i in range(trtllm_top.bit_length())}
        missing = trtllm_buckets - fi_buckets
        assert not missing, (
            f"At max_n={max_n}, fi's bucket set is missing power-of-2 "
            f"values that TRT-LLM's bucket set would include: "
            f"{sorted(missing)}. fi: {sorted(fi_buckets)}; "
            f"TRT-LLM: {sorted(trtllm_buckets)}."
        )


# =============================================================================
# Test Class: W4A16-specific contracts
# =============================================================================


@cute_dsl_available
@sm100_required
class TestCuteDslMoeW4A16:
    pytestmark = _requires_dsl_arch

    @pytest.mark.parametrize("use_wrapper", [False, True])
    @pytest.mark.parametrize("swap_ab", [False, True])
    def test_weight_scale_update(self, use_wrapper: bool, swap_ab: bool):
        if swap_ab and is_sm107():
            pytest.skip("swap_ab requires Blackwell SM100 or SM103")
        from flashinfer import CuteDslMoEWrapper, cute_dsl_fused_moe
        from flashinfer.fused_moe.cute_dsl.blackwell.moe_w4a16 import (
            DEFAULT_W4A16_MOE_TACTIC,
        )

        num_tokens, hidden_size, intermediate_size = 17, 256, 512
        num_experts, top_k = 8, 2
        tensors = create_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=top_k,
            swap_ab=swap_ab,
        )
        kwargs = {
            "x": tensors["x_bf16"],
            "x_sf": None,
            "token_selected_experts": tensors["token_selected_experts"],
            "token_final_scales": tensors["token_final_scales"],
            "w1_weight": tensors["w1_weight"],
            "w1_weight_sf": tensors["w1_weight_sf"],
            "w1_alpha": tensors["w1_alpha"],
            "fc2_input_scale": None,
            "w2_weight": tensors["w2_weight"],
            "w2_weight_sf": tensors["w2_weight_sf"],
            "w2_alpha": tensors["w2_alpha"],
        }
        if use_wrapper:
            moe = CuteDslMoEWrapper(
                num_experts=num_experts,
                top_k=top_k,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                use_cuda_graph=False,
                quant_mode="w4a16",
                swap_ab=swap_ab,
                use_fused_finalize=False,
            )
        else:
            moe = None

        def run():
            if moe is not None:
                return moe.run(**kwargs, tactic=DEFAULT_W4A16_MOE_TACTIC)
            return cute_dsl_fused_moe(
                **kwargs,
                num_experts=num_experts,
                top_k=top_k,
                quant_mode="w4a16",
                swap_ab=swap_ab,
                use_fused_finalize=False,
            )

        # Weight scales are serving-owned tensors and may be updated in place.
        # Reuse the same allocation to ensure W4A16 reads the current contents.
        result = run()
        assert_w4a16_bits(
            result, split_w4a16_reference_from_tensors(tensors, swap_ab=swap_ab)
        )
        assert torch.count_nonzero(result).item() > 0
        tensors["w1_weight_sf"].zero_()
        updated = run()
        assert_w4a16_bits(updated, torch.zeros_like(updated))

    @pytest.mark.parametrize("scale_axis", ["row", "k"])
    @pytest.mark.parametrize(
        "rows,route_tile,tactic",
        [
            pytest.param(128, 32, ((128, 32, 64), (1, 1), True), id="1cta"),
            pytest.param(256, 64, ((256, 64, 128), (2, 1), True), id="2cta"),
            pytest.param(256, 128, ((128, 128, 256), (2, 1), True), id="cluster2"),
        ],
    )
    def test_weight_scale_mapping(
        self,
        scale_axis: str,
        rows: int,
        route_tile: int,
        tactic: tuple,
    ):
        from flashinfer.cute_dsl.utils import convert_sf_to_mma_layout
        from flashinfer.fp4_quantization import block_scale_interleave
        from flashinfer.fused_moe.cute_dsl.blackwell.moe_w4a16 import (
            _run_grouped_gemm,
        )
        from flashinfer.tllm_enums import (
            DEFAULT_SWIGLU_ALPHA,
            DEFAULT_SWIGLU_BETA,
            DEFAULT_SWIGLU_LIMIT,
        )

        k = 256
        scale_k = k // 16
        weight = torch.full((1, rows, k // 2), 0x22, dtype=torch.uint8, device="cuda")
        # Cycle through positive normal E4M3 codes; 0x7F is NaN.
        if scale_axis == "row":
            scale_codes = 0x08 + torch.arange(rows, device="cuda") % (0x7F - 0x08)
            scale_codes = scale_codes[:, None].expand(rows, scale_k)
        else:
            scale_codes = 0x08 + torch.arange(scale_k, device="cuda")
            scale_codes = scale_codes[None, :].expand(rows, scale_k)
        scale_codes = scale_codes.to(torch.uint8).contiguous().unsqueeze(0)
        weight_sf = convert_sf_to_mma_layout(
            block_scale_interleave(scale_codes),
            m=rows,
            k=k,
            num_groups=1,
            sf_vec_size=16,
        )

        activations = torch.zeros((route_tile, k), dtype=torch.bfloat16, device="cuda")
        block_idx = torch.arange(scale_k, device="cuda")
        activations[block_idx, block_idx * 16] = 1
        output = torch.empty((route_tile, rows), dtype=torch.bfloat16, device="cuda")
        _run_grouped_gemm(
            weight=weight,
            weight_sf=weight_sf,
            activations=activations,
            tile_idx_to_expert_idx=torch.zeros(1, dtype=torch.int32, device="cuda"),
            tile_idx_to_mn_limit=torch.full(
                (1,), route_tile, dtype=torch.int32, device="cuda"
            ),
            num_non_exiting_tiles=torch.ones(1, dtype=torch.int32, device="cuda"),
            alpha=torch.ones(1, dtype=torch.float32, device="cuda"),
            output=output,
            num_local_experts=1,
            activation_type=None,
            swiglu_alpha=DEFAULT_SWIGLU_ALPHA,
            swiglu_beta=DEFAULT_SWIGLU_BETA,
            swiglu_limit=DEFAULT_SWIGLU_LIMIT,
            situ_beta=None,
            situ_linear_beta=None,
            use_fused_finalize=False,
            permuted_idx_to_expanded_idx=None,
            token_final_scales=None,
            enable_pdl=False,
            tactic=tactic,
            swap_ab=False,
        )

        expected = torch.zeros_like(output)
        expected[:scale_k] = (
            scale_codes.squeeze(0).view(torch.float8_e4m3fn).to(torch.bfloat16).T
        )
        assert_w4a16_bits(output, expected)

    @pytest.mark.parametrize(
        "route_tile,gemm1_tactic,gemm2_tactic",
        [
            pytest.param(
                8,
                ((128, 8, 256), (2, 1), True),
                ((128, 8, 256), (2, 1), True),
                id="route8-1cta",
            ),
            pytest.param(
                16,
                ((128, 16, 256), (1, 1), True),
                ((128, 16, 256), (1, 1), True),
                id="route16-1cta",
            ),
            pytest.param(
                32,
                ((128, 32, 256), (2, 1), True),
                ((256, 32, 256), (2, 1), True),
                id="route32-mixed",
            ),
            pytest.param(
                64,
                ((256, 64, 256), (2, 1), True),
                ((128, 64, 256), (2, 1), True),
                id="route64-mixed",
            ),
            pytest.param(
                128,
                ((256, 128, 256), (2, 1), True),
                ((256, 128, 256), (2, 1), True),
                id="route128-2cta",
            ),
            pytest.param(
                192,
                ((256, 192, 256), (2, 1), True),
                ((256, 192, 256), (2, 1), True),
                id="route192",
            ),
        ],
    )
    @pytest.mark.parametrize(
        "half_tile_tail", [False, True], ids=["tail1", "tail-half-plus1"]
    )
    @pytest.mark.parametrize("top_k", [2, 3])
    def test_route_tile_boundary_accuracy(
        self,
        route_tile: int,
        gemm1_tactic: tuple,
        gemm2_tactic: tuple,
        half_tile_tail: bool,
        top_k: int,
    ):
        from flashinfer.fused_moe.cute_dsl.blackwell.moe_w4a16 import (
            launch_w4a16_moe,
        )
        from flashinfer.fused_moe.cute_dsl.tuner import W4A16_MOE_TACTICS

        num_tokens = route_tile + (route_tile // 2 + 1 if half_tile_tail else 1)
        hidden_size, intermediate_size = 256, 512
        num_experts = 8
        tensors = create_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=top_k,
        )
        # Give each selected expert one full route tile and one boundary tile.
        tensors["token_selected_experts"][:] = torch.arange(
            top_k, device=tensors["token_selected_experts"].device
        )
        _, reference_inputs = _prepare_moe_quant_mode_inputs(tensors, "w4a16")
        tactic = (gemm1_tactic, gemm2_tactic)
        assert tactic in W4A16_MOE_TACTICS

        result = launch_w4a16_moe(
            x=tensors["x_bf16"],
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            w1_weight=tensors["w1_weight"],
            w1_weight_sf=tensors["w1_weight_sf"],
            w1_alpha=tensors["w1_alpha"],
            w2_weight=tensors["w2_weight"],
            w2_weight_sf=tensors["w2_weight_sf"],
            w2_alpha=tensors["w2_alpha"],
            num_experts=num_experts,
            num_local_experts=num_experts,
            local_expert_offset=0,
            moe_output=torch.empty(
                (num_tokens, hidden_size), dtype=torch.bfloat16, device="cuda"
            ),
            use_fused_finalize=False,
            enable_pdl=False,
            activation_type=ActivationType.Swiglu,
            tactic=tactic,
        )
        ref_output = _compute_moe_quant_mode_reference(
            tensors,
            "w4a16",
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_tokens=num_tokens,
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation_type=ActivationType.Swiglu,
            **reference_inputs,
        )

        _assert_moe_quant_mode_reference(result, ref_output, "w4a16")

    @pytest.mark.parametrize(
        "tactic",
        [
            ((256, 128, 256), (2, 1), True),
            ((128, 8, 256), (1, 1), True),
        ],
    )
    def test_unfused_batch_invariant(self, tactic: tuple):
        from flashinfer import cute_dsl_fused_moe
        from flashinfer.fused_moe.cute_dsl.tuner import W4A16_MOE_TACTICS

        pool, hidden_size, intermediate_size = 1024, 2688, 1856
        num_experts, top_k = 128, 6
        assert (tactic, tactic) in W4A16_MOE_TACTICS
        tensors = create_moe_tensors(
            num_tokens=pool,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=top_k,
            gated=False,
        )

        def run(rows):
            return cute_dsl_fused_moe(
                x=tensors["x_bf16"][rows].contiguous(),
                x_sf=None,
                token_selected_experts=tensors["token_selected_experts"][
                    rows
                ].contiguous(),
                token_final_scales=tensors["token_final_scales"][rows].contiguous(),
                w1_weight=tensors["w1_weight"],
                w1_weight_sf=tensors["w1_weight_sf"],
                w1_alpha=tensors["w1_alpha"],
                fc2_input_scale=None,
                w2_weight=tensors["w2_weight"],
                w2_weight_sf=tensors["w2_weight_sf"],
                w2_alpha=tensors["w2_alpha"],
                num_experts=num_experts,
                top_k=top_k,
                quant_mode="w4a16",
                use_fused_finalize=False,
                activation_type=ActivationType.Relu2.value,
                tactic=(tactic, tactic),
            )

        gen = torch.Generator(device="cuda").manual_seed(0)
        probe = 5
        alone = run(torch.tensor([probe], device="cuda"))[0]
        for m in (2, 7, 64, 65, 513, pool):
            rows = torch.randperm(pool, device="cuda", generator=gen)[:m]
            rows[m // 2] = probe
            assert torch.equal(run(rows)[m // 2], alone), m
        full = run(torch.arange(pool, device="cuda"))
        perm = torch.randperm(pool, device="cuda", generator=gen)
        assert torch.equal(run(perm), full[perm])

    @pytest.mark.parametrize("enable_pdl", [False, True])
    def test_dynamic_counter_concurrent_streams_and_graphs(self, enable_pdl: bool):
        """Multi-wave dynamic counter scheduling stays bit-exact across
        concurrent streams and independent CUDA Graph replays with mutated
        routing inputs, both with PDL off and on."""
        if is_sm107():
            pytest.skip("swap_ab W4A16 requires Blackwell SM100 or SM103")
        from flashinfer.cute_dsl.utils import get_max_active_clusters
        from flashinfer.fused_moe.cute_dsl.blackwell.moe_w4a16 import (
            _uses_dynamic_scheduler,
            launch_w4a16_moe,
        )
        from flashinfer.fused_moe.cute_dsl.moe_utils import (
            get_max_num_permuted_tokens,
        )

        num_tokens, hidden_size, intermediate_size = 256, 2048, 5120
        num_experts, num_local_experts, local_expert_offset, top_k = 512, 64, 64, 22
        gemm_tactic = ((256, 32, 256), (2, 1), True)
        tactic = (gemm_tactic, gemm_tactic)

        base = create_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_local_experts,
            top_k=top_k,
            gated=False,
            swap_ab=True,
        )
        max_active_clusters = get_max_active_clusters(2)
        route_slots = get_max_num_permuted_tokens(
            num_tokens, top_k, num_local_experts, 32
        )
        assert _uses_dynamic_scheduler(
            m=intermediate_size,
            n=route_slots,
            tactic=gemm_tactic,
            max_active_clusters=max_active_clusters,
            k=hidden_size,
            num_tokens=num_tokens,
        )
        assert _uses_dynamic_scheduler(
            m=hidden_size,
            n=route_slots,
            tactic=gemm_tactic,
            max_active_clusters=max_active_clusters,
            k=intermediate_size,
            num_tokens=num_tokens,
        )
        # Ultra-low token counts (<= 4), single-K-tile GEMMs (k_tiles <= 1),
        # and short-K low-latency decode tiles (route_tile < 64 and k_tiles <= 3)
        # stay static to avoid counter acquisition and atomic overhead.
        assert not _uses_dynamic_scheduler(
            m=hidden_size,
            n=route_slots,
            tactic=gemm_tactic,
            max_active_clusters=max_active_clusters,
            k=intermediate_size,
            num_tokens=4,
        )
        assert not _uses_dynamic_scheduler(
            m=hidden_size,
            n=route_slots,
            tactic=gemm_tactic,
            max_active_clusters=max_active_clusters,
            k=512,
            num_tokens=num_tokens,
        )
        assert not _uses_dynamic_scheduler(
            m=hidden_size,
            n=route_slots,
            tactic=((256, 64, 256), (2, 1), True),
            max_active_clusters=max_active_clusters,
            k=256,
            num_tokens=num_tokens,
        )
        assert not _uses_dynamic_scheduler(
            m=hidden_size,
            n=route_slots,
            tactic=((256, 128, 256), (2, 1), True),
            max_active_clusters=max_active_clusters,
            k=256,
            num_tokens=num_tokens,
        )
        # Single-expert sparse fixture produces 1 route tile (20 M-clusters),
        # which must fit in a single wave so graph replay tests both branches.
        gemm1_m_clusters = intermediate_size // gemm_tactic[0][0]
        gemm2_m_clusters = hidden_size // gemm_tactic[0][0]
        assert gemm1_m_clusters <= max_active_clusters

        def make_batch(seed: int, *, sparse: bool = False):
            gen = torch.Generator(device="cuda").manual_seed(seed)
            x = torch.randn(
                (num_tokens, hidden_size),
                dtype=torch.bfloat16,
                device="cuda",
                generator=gen,
            )
            if sparse:
                # Route all 16 local rows to a single local expert (1 route tile)
                # so GEMM1 work stays within max_active_clusters (single-wave).
                ids = torch.randint(
                    0,
                    local_expert_offset,
                    (num_tokens, top_k),
                    dtype=torch.int32,
                    device="cuda",
                    generator=gen,
                )
                ids[:16, 0] = local_expert_offset
            else:
                # Guarantee multi-wave local work (> max_active_clusters) while
                # mixing local and non-local experts.
                scores = torch.randn(
                    (num_tokens, num_experts),
                    dtype=torch.float32,
                    device="cuda",
                    generator=gen,
                )
                scores[
                    :, local_expert_offset : local_expert_offset + num_local_experts
                ] += 1.5
                ids = torch.topk(scores, top_k, dim=-1).indices.to(torch.int32)
                local_mask = (ids >= local_expert_offset) & (
                    ids < local_expert_offset + num_local_experts
                )
                local_counts = torch.bincount(
                    ids[local_mask] - local_expert_offset, minlength=num_local_experts
                )
                active_route_tiles = int(((local_counts + 31) // 32).sum().item())
                # Both GEMM1 (k_tiles=8) and GEMM2 (k_tiles=20) use 2 tile-info
                # stages on this low-latency tile (route_tile=32), so the kernel
                # enters dynamic atomic claiming strictly above
                # (num_tile_info_stage + 1) == 3 waves.
                min_dynamic_waves = 3
                assert (
                    gemm1_m_clusters * active_route_tiles
                    > min_dynamic_waves * max_active_clusters
                )
                assert (
                    gemm2_m_clusters * active_route_tiles
                    > min_dynamic_waves * max_active_clusters
                )
            scales = torch.rand(
                (num_tokens, top_k),
                dtype=torch.float32,
                device="cuda",
                generator=gen,
            )
            batch_tensors = {
                **base,
                "x_bf16": x,
                "token_selected_experts": ids,
                "token_final_scales": scales,
            }
            ref = split_w4a16_reference_from_tensors(
                batch_tensors,
                swap_ab=True,
                activation_type=ActivationType.Relu2,
                local_expert_offset=local_expert_offset,
            )
            return x, ids, scales, ref

        def run_moe(x, ids, scales, out):
            return launch_w4a16_moe(
                x=x,
                token_selected_experts=ids,
                token_final_scales=scales,
                w1_weight=base["w1_weight"],
                w1_weight_sf=base["w1_weight_sf"],
                w1_alpha=base["w1_alpha"],
                w2_weight=base["w2_weight"],
                w2_weight_sf=base["w2_weight_sf"],
                w2_alpha=base["w2_alpha"],
                num_experts=num_experts,
                num_local_experts=num_local_experts,
                local_expert_offset=local_expert_offset,
                moe_output=out,
                use_fused_finalize=False,
                enable_pdl=enable_pdl,
                activation_type=ActivationType.Relu2,
                tactic=tactic,
                swap_ab=True,
            )

        batches = [
            make_batch(101),
            make_batch(202),
            make_batch(303),
            make_batch(404),
            make_batch(505, sparse=True),
        ]
        # Warm up compilation and pre-zeroed capture pool outside streams/graphs.
        warm_out = torch.empty(
            (num_tokens, hidden_size), dtype=torch.bfloat16, device="cuda"
        )
        run_moe(*batches[0][:3], warm_out)
        torch.cuda.synchronize()
        assert_w4a16_bits(warm_out, batches[0][3])

        # 1) Concurrent eager streams running back-to-back multi-wave launches.
        streams = [torch.cuda.Stream() for _ in range(3)]
        eager_outs = [
            torch.empty((num_tokens, hidden_size), dtype=torch.bfloat16, device="cuda")
            for _ in range(3)
        ]
        for _ in range(3):
            for idx, stream in enumerate(streams):
                with torch.cuda.stream(stream):
                    run_moe(*batches[idx][:3], eager_outs[idx])
        torch.cuda.synchronize()
        for idx in range(3):
            assert_w4a16_bits(eager_outs[idx], batches[idx][3])

        # 2) Independent CUDA Graph captures + concurrent replays + concurrent eager,
        # then replay again after mutating static routing/activation inputs.
        static_inputs = [
            (b[0].clone(), b[1].clone(), b[2].clone()) for b in batches[:2]
        ]
        graph_outs = [
            torch.empty((num_tokens, hidden_size), dtype=torch.bfloat16, device="cuda")
            for _ in range(2)
        ]
        graphs = []
        try:
            for idx in range(2):
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=streams[idx]):
                    run_moe(*static_inputs[idx], graph_outs[idx])
                graphs.append(g)

            for _ in range(3):
                for idx in range(2):
                    with torch.cuda.stream(streams[idx]):
                        graphs[idx].replay()
                with torch.cuda.stream(streams[2]):
                    run_moe(*batches[2][:3], eager_outs[2])
            torch.cuda.synchronize()
            assert_w4a16_bits(graph_outs[0], batches[0][3])
            assert_w4a16_bits(graph_outs[1], batches[1][3])
            assert_w4a16_bits(eager_outs[2], batches[2][3])

            # Mutate routing inputs in place (multi-wave -> different multi-wave
            # and multi-wave -> sparse single-wave) and replay concurrently.
            updated = (batches[3], batches[4])
            for idx, new_b in enumerate(updated):
                static_inputs[idx][0].copy_(new_b[0])
                static_inputs[idx][1].copy_(new_b[1])
                static_inputs[idx][2].copy_(new_b[2])
            torch.cuda.synchronize()

            for _ in range(3):
                for idx in range(2):
                    with torch.cuda.stream(streams[idx]):
                        graphs[idx].replay()
                with torch.cuda.stream(streams[2]):
                    run_moe(*batches[0][:3], eager_outs[2])
            torch.cuda.synchronize()
            assert_w4a16_bits(graph_outs[0], updated[0][3])
            assert_w4a16_bits(graph_outs[1], updated[1][3])
            assert_w4a16_bits(eager_outs[2], batches[0][3])
            assert not torch.equal(graph_outs[0], batches[0][3])
            assert not torch.equal(graph_outs[1], batches[1][3])
        finally:
            for g in graphs:
                g.reset()

    def test_dynamic_counter_per_thread_stream_thread_exit(self):
        """CU_STREAM_PER_THREAD (0x2) counters are owned by thread lifetime and
        stay alive after thread exit until queued GPU work completes."""
        import gc
        import os
        import threading
        import weakref

        import cuda.bindings.driver as cuda

        if is_sm107():
            pytest.skip("swap_ab W4A16 requires Blackwell SM100 or SM103")
        if os.environ.get("CUDA_LAUNCH_BLOCKING", "0") not in ("", "0"):
            pytest.skip("CUDA_LAUNCH_BLOCKING blocks gated async stream work")
        from flashinfer.fused_moe.cute_dsl.blackwell import moe_w4a16

        device = torch.device("cuda")
        # Warm up device context, gate buffer, release stream, and capture pool
        # before opening any gated per-thread work.
        gate = torch.zeros((1,), dtype=torch.int32, device=device)
        release_stream = torch.cuda.Stream(device=device)
        moe_w4a16._acquire_sched_counter(device)
        torch.cuda.synchronize()

        worker1_state: dict[str, object] = {}
        worker2_state: dict[str, object] = {}
        errors: list[BaseException] = []

        def worker1() -> None:
            try:
                per_thread_stream = torch.cuda.ExternalStream(2)
                with torch.cuda.stream(per_thread_stream):
                    counter, event = moe_w4a16._acquire_sched_counter(device)
                    assert event is not None
                    (err,) = cuda.cuStreamWaitValue32(
                        cuda.CUstream(per_thread_stream.cuda_stream),
                        gate.data_ptr(),
                        1,
                        cuda.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_GEQ.value,
                    )
                    if err != cuda.CUresult.CUDA_SUCCESS:
                        raise RuntimeError(f"cuStreamWaitValue32 failed: {err}")
                    counter.zero_()
                    event.record(per_thread_stream)
                    worker1_state["counter_ref"] = weakref.ref(counter)
                    worker1_state["counter_ptr"] = counter.data_ptr()
                    worker1_state["event"] = event
            except BaseException as exc:  # pragma: no cover - surfaced below
                errors.append(exc)

        def worker2() -> None:
            try:
                per_thread_stream = torch.cuda.ExternalStream(2)
                with torch.cuda.stream(per_thread_stream):
                    counter, event = moe_w4a16._acquire_sched_counter(device)
                    assert event is not None
                    worker2_state["counter_ptr"] = counter.data_ptr()
                    worker2_state["same_as_worker1"] = (
                        counter is worker1_state["counter_ref"]()
                    )
                    worker2_state["event"] = event
            except BaseException as exc:  # pragma: no cover - surfaced below
                errors.append(exc)

        def release_gate() -> None:
            with torch.cuda.stream(release_stream):
                gate.fill_(1)
            release_stream.synchronize()

        def join_or_unblock(worker: threading.Thread, name: str) -> None:
            worker.join(timeout=10.0)
            if worker.is_alive():
                release_gate()
                worker.join(timeout=10.0)
                pytest.fail(f"{name} timed out before gate release")

        try:
            t1 = threading.Thread(target=worker1)
            t1.start()
            join_or_unblock(t1, "worker1")
            assert not errors, f"Worker1 errors: {errors}"

            event1 = worker1_state["event"]
            counter1_ref = worker1_state["counter_ref"]
            counter1_ptr = worker1_state["counter_ptr"]
            assert isinstance(event1, torch.cuda.Event)
            assert isinstance(counter1_ref, weakref.ReferenceType)

            # While worker1's gated work is still pending, GC and reaping must
            # keep its retired counter alive and prevent reuse by new workers.
            gc.collect()
            assert not event1.query()
            assert counter1_ref() is not None
            moe_w4a16._acquire_sched_counter(device)
            gc.collect()
            assert not event1.query()
            assert counter1_ref() is not None
            with moe_w4a16._sched_counter_lock:
                assert any(
                    c.data_ptr() == counter1_ptr
                    for c, _ in moe_w4a16._retired_sched_counters
                )

            t2 = threading.Thread(target=worker2)
            t2.start()
            join_or_unblock(t2, "worker2")
            assert not errors, f"Worker2 errors: {errors}"
            assert not worker2_state["same_as_worker1"]
            assert worker2_state["counter_ptr"] != counter1_ptr

            # Releasing the gate lets worker1's queued work finish; subsequent
            # reaping must drop the retired counter so GC can collect it.
            release_gate()
            event1.synchronize()
            event2 = worker2_state["event"]
            assert isinstance(event2, torch.cuda.Event)
            event2.synchronize()
            assert event1.query()

            gc.collect()
            moe_w4a16._acquire_sched_counter(device)
            gc.collect()
            assert counter1_ref() is None
            with moe_w4a16._sched_counter_lock:
                assert len(moe_w4a16._retired_sched_counters) == 0
        finally:
            release_gate()
            torch.cuda.synchronize()
            gc.collect()
            moe_w4a16._acquire_sched_counter(device)

    def test_dynamic_counter_capture_pool_ready_and_fallback(self):
        """First eager acquisition populates ready slots for immediate capture,
        in-flight pending refills never query CUDA events during capture, and
        fallback allocations stay distinct within one graph and release afterward."""
        from flashinfer.fused_moe.cute_dsl.blackwell import moe_scheduler

        device = torch.device("cuda")
        dev_idx = (
            device.index if device.index is not None else torch.cuda.current_device()
        )
        # Ensure pool exists and reset to verify cold initial fill makes slots
        # immediately ready on the very first eager call without user sync.
        moe_scheduler.acquire_sched_counter(device)
        with moe_scheduler._sched_counter_lock:
            pool = moe_scheduler._sched_capture_pools[dev_idx]
            saved_state = (
                pool.active_chunk,
                pool.next_idx,
                list(pool.ready_chunks),
                list(pool.pending_chunks),
                pool.remaining,
                pool.pending_slots,
            )
            pool.active_chunk = None
            pool.next_idx = 0
            pool.ready_chunks.clear()
            pool.pending_chunks.clear()
            pool.remaining = 0
            pool.pending_slots = 0

        capture_stream = torch.cuda.Stream(device=device)
        try:
            # 1) Single eager call synchronously readies the first chunk.
            moe_scheduler.acquire_sched_counter(device)
            with moe_scheduler._sched_counter_lock:
                assert pool.remaining >= moe_scheduler._SCHED_CAPTURE_POOL_CHUNK

            g = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(g, stream=capture_stream):
                    c0, e0 = moe_scheduler.acquire_sched_counter(device)
                assert e0 is None
                with moe_scheduler._sched_counter_lock:
                    assert len(pool.capture_fallbacks) == 0
                    assert pool.active_chunk is not None
                    base = pool.active_chunk.data_ptr()
                    end = (
                        base
                        + pool.active_chunk.numel() * pool.active_chunk.element_size()
                    )
                    assert base <= c0.data_ptr() < end
            finally:
                g.reset()

            # 2) Empty ready pool with a pending refill event must NOT call
            # event.query() during capture (which would invalidate the stream)
            # and must keep fallback addresses distinct within one graph.
            pending_chunk = torch.zeros((4, 2), dtype=torch.int32, device=device)
            pending_ev = torch.cuda.Event()
            pending_ev.record(torch.cuda.current_stream(device))
            with moe_scheduler._sched_counter_lock:
                pool.active_chunk = None
                pool.next_idx = 0
                pool.ready_chunks.clear()
                pool.pending_chunks = [(pending_chunk, pending_ev)]
                pool.remaining = 0
                pool.pending_slots = pending_chunk.size(0)

            g_fb1 = torch.cuda.CUDAGraph()
            g_fb2 = torch.cuda.CUDAGraph()
            ptrs1 = []
            ptrs2 = []
            try:
                with torch.cuda.graph(g_fb1, stream=capture_stream):
                    for _ in range(4):
                        c, _ = moe_scheduler.acquire_sched_counter(device)
                        ptrs1.append(c.data_ptr())
                assert len(set(ptrs1)) == 4
                with moe_scheduler._sched_counter_lock:
                    retained = sum(
                        len(tensors) for _, tensors in pool.capture_fallbacks.values()
                    )
                    assert retained == 4

                # Capturing a second graph without any eager call must replace
                # the previous capture's fallback entries rather than growing
                # unboundedly, while leaving both captured graphs replayable.
                with torch.cuda.graph(g_fb2, stream=capture_stream):
                    for _ in range(2):
                        c, _ = moe_scheduler.acquire_sched_counter(device)
                        ptrs2.append(c.data_ptr())
                assert len(set(ptrs2)) == 2
                with moe_scheduler._sched_counter_lock:
                    retained = sum(
                        len(tensors) for _, tensors in pool.capture_fallbacks.values()
                    )
                    assert retained == 2

                g_fb1.replay()
                g_fb2.replay()
                torch.cuda.synchronize()
            finally:
                g_fb1.reset()
                g_fb2.reset()
        finally:
            with moe_scheduler._sched_counter_lock:
                (
                    pool.active_chunk,
                    pool.next_idx,
                    pool.ready_chunks,
                    pool.pending_chunks,
                    pool.remaining,
                    pool.pending_slots,
                ) = saved_state

        moe_scheduler.acquire_sched_counter(device)
        with moe_scheduler._sched_counter_lock:
            assert len(pool.capture_fallbacks) == 0


# =============================================================================
# Test Class: Functional API (cute_dsl_fused_moe)
# =============================================================================


@cute_dsl_available
@sm10x_required
class TestCuteDslFusedMoeFunctional:
    """Tests for the functional API: cute_dsl_fused_moe."""

    pytestmark = _requires_dsl_arch

    @pytest.mark.parametrize(
        "hidden_size,intermediate_size", [(256, 512), (1024, 2048)]
    )
    @pytest.mark.parametrize(
        "quant_mode,use_per_token_activation", _MOE_QUANT_MODE_CASES
    )
    @pytest.mark.parametrize("top_k", [1, 2, 8])
    @pytest.mark.parametrize("num_tokens", [128, 515, 1024])
    @pytest.mark.parametrize("num_experts", [256, 384])
    @pytest.mark.parametrize(
        "activation_type", [ActivationType.Swiglu, ActivationType.Relu2]
    )
    def test_numerical_accuracy(
        self,
        activation_type: ActivationType,
        num_tokens: int,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int,
        quant_mode: str,
        use_per_token_activation: bool,
    ):
        """Accuracy test for functional API across configurations."""
        self._run_numerical_accuracy(
            activation_type,
            num_tokens,
            top_k,
            hidden_size,
            intermediate_size,
            num_experts,
            quant_mode,
            use_per_token_activation,
            use_fused_finalize=_use_fused_finalize_for_quant_mode(quant_mode),
        )

    @pytest.mark.parametrize(
        "quant_mode,intermediate_size",
        [
            # intermediate_size % (128 * sf_vec_size) != 0: the act-fusion epilogue's last N
            # subtile row is partial, so its scale-factor store must stop at the N boundary.
            # (The mxfp8 scalar-byte path is covered by the mxfp8 cases below at
            # intermediate_size 128, already short of its 128 * 32 tile.)
            pytest.param("w4a4", 768, id="w4a4-interm768"),
            pytest.param("w4a4", 1152, id="w4a4-interm1152"),
        ],
    )
    @pytest.mark.parametrize(
        "activation_type", [ActivationType.Swiglu, ActivationType.Relu2]
    )
    def test_numerical_accuracy_ragged_sf_n(
        self, activation_type: ActivationType, quant_mode: str, intermediate_size: int
    ):
        """Accuracy with an intermediate size that is not a multiple of the scale-factor tile."""
        self._run_numerical_accuracy(
            activation_type,
            128,
            2,
            256,
            intermediate_size,
            256,
            quant_mode,
            False,
            use_fused_finalize=_use_fused_finalize_for_quant_mode(quant_mode),
        )

    @pytest.mark.parametrize(
        "quant_mode,activation_type,num_tokens,top_k,hidden_size,intermediate_size,num_experts,use_per_token_activation,swap_ab,tactic,situ_beta,situ_linear_beta",
        [
            pytest.param(
                "w4a4",
                activation_type,
                num_tokens,
                top_k,
                hidden_size,
                intermediate_size,
                num_experts,
                use_per_token_activation,
                swap_ab,
                None,
                None,
                None,
                id=f"{name}-swap-ab-{swap_ab}",
            )
            for swap_ab in (False, True)
            for name, activation_type, num_tokens, top_k, hidden_size, intermediate_size, num_experts, use_per_token_activation in (
                (
                    "swiglu-per-tensor",
                    ActivationType.Swiglu,
                    128,
                    1,
                    256,
                    512,
                    256,
                    False,
                ),
                (
                    "relu2-per-token",
                    ActivationType.Relu2,
                    515,
                    8,
                    1024,
                    2048,
                    384,
                    True,
                ),
            )
        ]
        + [
            pytest.param(
                quant_mode,
                activation_type,
                17,
                2,
                256,
                128,
                2,
                False,
                True,
                tactic,
                situ_beta,
                situ_linear_beta,
                id=f"{quant_mode}-{activation}-{tile}",
                marks=mxfp8_required,
            )
            for quant_mode in ("w4a8", "mxfp8")
            for activation, activation_type, situ_beta, situ_linear_beta in (
                ("swiglu", ActivationType.Swiglu, None, None),
                ("situ-gate", ActivationType.Swiglu, 1.75, None),
                ("situ-gate-and-up", ActivationType.Swiglu, 0.8, 1.5),
                ("clamped-relu2", ActivationType.ClampedRelu2, None, None),
            )
            for tile, tactic in (
                (
                    "n16",
                    (
                        16,
                        ((128, 16), (1, 1), False),
                        ((128, 16), (1, 1), False),
                        (None, None),
                        True,
                    ),
                ),
                (
                    "n128-two-cta",
                    (
                        128,
                        ((256, 128), (2, 1), False),
                        ((256, 128), (2, 1), False),
                        (None, None),
                        True,
                    ),
                ),
            )
        ],
    )
    def test_deterministic_finalize_numerical_accuracy(
        self,
        quant_mode: str,
        activation_type: ActivationType,
        num_tokens: int,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int,
        use_per_token_activation: bool,
        swap_ab: bool,
        tactic,
        situ_beta,
        situ_linear_beta,
    ):
        if swap_ab and is_sm107():
            pytest.skip("swap_ab requires Blackwell SM100 or SM103")
        self._run_numerical_accuracy(
            activation_type,
            num_tokens,
            top_k,
            hidden_size,
            intermediate_size,
            num_experts,
            quant_mode,
            use_per_token_activation,
            use_fused_finalize=False,
            swap_ab=swap_ab,
            tactic=tactic,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            clamped_relu2_limit=(
                torch.tensor([0.3], dtype=torch.float32, device="cuda")
                if activation_type == ActivationType.ClampedRelu2
                else None
            ),
        )

    @pytest.mark.parametrize(
        "quant_mode,use_per_token_activation,use_fused_finalize,hidden_sizes",
        [
            pytest.param("w4a4", False, True, (256, 384), id="w4a4-per-tensor"),
            pytest.param("w4a4", True, True, (256, 384), id="w4a4-per-token"),
            pytest.param("w4a16", False, False, (256, 384, 256), id="w4a16-ordinary"),
        ],
    )
    def test_finalize_handles_cluster_padding_and_partial_tiles(
        self,
        quant_mode: str,
        use_per_token_activation: bool,
        use_fused_finalize: bool,
        hidden_sizes: tuple[int, ...],
        monkeypatch: pytest.MonkeyPatch,
    ):
        from flashinfer.autotuner import AutoTuner

        if quant_mode == "w4a4":
            # hidden=256 leaves one padding CTA in the N=256, cluster_n=2
            # configuration. hidden=384 also gives the second CTA a partial tile.
            # Force the 256-row route so both cases execute the kernel path that
            # previously had to be filtered out.
            tail_config = (
                256,
                ((256, 128), (2, 1), False),
                ((256, 256), (2, 2), False),
            )
        elif quant_mode == "w4a16":
            # The same cache sees a full cluster, a padding peer, then a full
            # cluster again, including route tails with deterministic finalize.
            tail_config = (
                ((256, 128, 256), (2, 1), True),
                ((256, 128, 256), (2, 1), True),
            )
        else:
            raise ValueError(f"unsupported quant_mode {quant_mode!r}")

        def choose_tail_config(
            _self, _custom_op, runners, _tuning_config, _inputs, **_kwargs
        ):
            return runners[0], tail_config

        monkeypatch.setattr(AutoTuner, "choose_one", choose_tail_config)
        for hidden_size in hidden_sizes:
            self._run_numerical_accuracy(
                activation_type=ActivationType.Relu2,
                num_tokens=128,
                top_k=2,
                hidden_size=hidden_size,
                intermediate_size=512,
                num_experts=8,
                quant_mode=quant_mode,
                use_per_token_activation=use_per_token_activation,
                use_fused_finalize=use_fused_finalize,
            )

    def _run_numerical_accuracy(
        self,
        activation_type: ActivationType,
        num_tokens: int,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int,
        quant_mode: str,
        use_per_token_activation: bool,
        use_fused_finalize: bool,
        swap_ab: bool = False,
        tactic=None,
        situ_beta=None,
        situ_linear_beta=None,
        clamped_relu2_limit=None,
    ):
        from flashinfer import cute_dsl_fused_moe

        _, gated = normalize_cute_dsl_moe_activation_type(activation_type)
        num_local_experts = num_experts

        if quant_mode in ("w4a4", "w4a16"):
            tensors = create_moe_tensors(
                num_tokens=num_tokens,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                num_experts=num_experts,
                num_local_experts=num_local_experts,
                top_k=top_k,
                gated=gated,
                swap_ab=swap_ab,
                use_per_token_activation=use_per_token_activation,
            )
        elif quant_mode in ("w4a8", "mxfp8"):
            from flashinfer import mxfp8_quantize
            from flashinfer.fused_moe import (
                CuteDslConfig,
                QuantConfig,
                QuantFormat,
                ReLU2,
                SwiGLU,
            )

            torch.manual_seed(42)
            device = torch.device("cuda")
            x_bf16 = (
                torch.randn(
                    num_tokens, hidden_size, dtype=torch.bfloat16, device=device
                )
                / 2
            )
            x, x_sf = mxfp8_quantize(
                x_bf16, is_sf_swizzled_layout=False, alignment=128, backend="cuda"
            )
            if quant_mode == "w4a8":
                weight_format = QuantFormat.MXFP4
            elif quant_mode == "mxfp8":
                weight_format = QuantFormat.MXFP8
            else:
                raise ValueError(f"Unsupported test quant_mode {quant_mode!r}")
            weights = CuteDslConfig.prepare_weights(
                torch.randn(
                    num_experts,
                    (2 if gated else 1) * intermediate_size,
                    hidden_size,
                    device=device,
                    dtype=torch.bfloat16,
                )
                / 4,
                torch.randn(
                    num_experts,
                    hidden_size,
                    intermediate_size,
                    device=device,
                    dtype=torch.bfloat16,
                )
                / 4,
                quant=QuantConfig(weight_format, QuantFormat.MXFP8),
                activation=SwiGLU() if gated else ReLU2(),
                swap_ab=swap_ab,
                num_local_experts=num_local_experts,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
            )
            assert weights.get("gated_weight_group_size") == (
                (16 if swap_ab else 64) if gated else None
            )
            tensors = dict(
                x=x,
                x_sf=x_sf.view(torch.uint8).reshape(num_tokens, hidden_size // 32),
                fc2_input_scale=None,
                token_selected_experts=torch.arange(
                    top_k, device=device, dtype=torch.int32
                )
                .expand(num_tokens, top_k)
                .contiguous(),
                token_final_scales=torch.full(
                    (num_tokens, top_k), 1 / top_k, dtype=torch.float32, device=device
                ),
                **weights,
            )
        else:
            raise ValueError(f"Unsupported test quant_mode {quant_mode!r}")
        api_inputs, reference_inputs = _prepare_moe_quant_mode_inputs(
            tensors, quant_mode
        )

        inputs = dict(
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            w1_weight=tensors["w1_weight"],
            w1_weight_sf=tensors["w1_weight_sf"],
            w1_alpha=tensors["w1_alpha"],
            w2_weight=tensors["w2_weight"],
            w2_weight_sf=tensors["w2_weight_sf"],
            w2_alpha=tensors["w2_alpha"],
            **api_inputs,
        )
        config = dict(
            num_experts=num_experts,
            top_k=top_k,
            num_local_experts=num_local_experts,
            activation_type=activation_type,
            use_fused_finalize=use_fused_finalize,
            quant_mode=quant_mode,
            swap_ab=swap_ab,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            clamped_relu2_limit=clamped_relu2_limit,
        )
        result = cute_dsl_fused_moe(**inputs, **config, tactic=tactic)

        assert result.shape == (num_tokens, hidden_size)
        assert result.dtype == torch.bfloat16
        assert not torch.isnan(result).any()
        assert not torch.isinf(result).any()

        ref_output = _compute_moe_quant_mode_reference(
            tensors,
            quant_mode,
            swap_ab=swap_ab,
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_tokens=num_tokens,
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation_type=activation_type,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            clamped_relu2_limit=clamped_relu2_limit,
            **reference_inputs,
        )

        _assert_moe_quant_mode_reference(result, ref_output, quant_mode, swap_ab)

        if quant_mode in ("w4a8", "mxfp8"):
            from flashinfer import CuteDslMoEWrapper

            wrapper = CuteDslMoEWrapper(
                **config,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                use_cuda_graph=True,
            )
            wrapped = wrapper.run(**inputs, tactic=tactic)
            _assert_moe_quant_mode_reference(wrapped, ref_output, quant_mode, swap_ab)
            if situ_beta is not None:
                swiglu_reference = _compute_moe_quant_mode_reference(
                    tensors, quant_mode, swap_ab=swap_ab
                )
                assert not torch.equal(ref_output, swiglu_reference)

            invalid = dict(inputs, w1_weight=inputs["w1_weight"].to(torch.bfloat16))
            with pytest.raises(TypeError, match="GEMM1 and GEMM2 weights"):
                wrapper.run(**invalid, tactic=tactic)
            with pytest.raises(TypeError, match="GEMM1 and GEMM2 weights"):
                cute_dsl_fused_moe(**invalid, **config, tactic=tactic)

    @pytest.mark.parametrize("use_per_token_activation", [False, True])
    @pytest.mark.parametrize("swap_ab", [False, True])
    def test_clamped_relu2_accuracy(
        self, use_per_token_activation: bool, swap_ab: bool
    ):
        """Accuracy test for the non-gated clamped ReLU^2 (W4A4)."""
        from flashinfer import cute_dsl_fused_moe

        if is_sm107():
            pytest.skip("SM107 gather grouped GEMM does not implement ClampedRelu2")

        activation_type = ActivationType.ClampedRelu2
        num_tokens, hidden_size, intermediate_size = 128, 1024, 512
        num_experts, top_k = 32, 2
        # The FC1 output has std ~0.3 here, so this limit clamps most of the
        # positive outputs.
        clamped_relu2_limit = 0.25

        tensors = create_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=top_k,
            gated=False,
            use_per_token_activation=use_per_token_activation,
            swap_ab=swap_ab,
        )
        api_inputs, reference_inputs = _prepare_moe_quant_mode_inputs(tensors, "w4a4")

        inputs = dict(
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            w1_weight=tensors["w1_weight"],
            w1_weight_sf=tensors["w1_weight_sf"],
            w1_alpha=tensors["w1_alpha"],
            w2_weight=tensors["w2_weight"],
            w2_weight_sf=tensors["w2_weight_sf"],
            w2_alpha=tensors["w2_alpha"],
            **api_inputs,
        )
        limit = torch.tensor([clamped_relu2_limit], dtype=torch.float32, device="cuda")
        config = dict(
            num_experts=num_experts,
            top_k=top_k,
            activation_type=activation_type,
            quant_mode="w4a4",
            clamped_relu2_limit=limit,
            swap_ab=swap_ab,
            use_fused_finalize=not swap_ab,
        )
        result = cute_dsl_fused_moe(**inputs, **config)

        ref_output = compute_reference_moe_fp4(
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_tokens=num_tokens,
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation_type=activation_type,
            clamped_relu2_limit=clamped_relu2_limit,
            **reference_inputs,
        )

        relu2_ref_output = compute_reference_moe_fp4(
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_tokens=num_tokens,
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation_type=ActivationType.Relu2,
            **reference_inputs,
        )

        passed, percent_within, atol = check_accuracy(result, ref_output)
        assert passed, (
            f"Only {percent_within * 100:.2f}% within tolerance (atol={atol:.4f})"
        )
        clamped_error = torch.mean(torch.abs(result.float() - ref_output)).item()
        relu2_error = torch.mean(torch.abs(result.float() - relu2_ref_output)).item()
        assert clamped_error < 0.5 * relu2_error, (
            f"ClampedRelu2 output is not closer to its reference "
            f"({clamped_error:.4f}) than to the ReLU^2 reference ({relu2_error:.4f})"
        )
        if swap_ab:
            from flashinfer import CuteDslMoEWrapper

            exact = _compute_moe_quant_mode_reference(
                tensors,
                "w4a4",
                swap_ab=True,
                activation_type=activation_type,
                clamped_relu2_limit=limit,
            )
            assert_cute_dsl_moe_bits(result, exact)
            wrapper = CuteDslMoEWrapper(
                **config,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                use_cuda_graph=True,
            )
            wrapper.run(**inputs)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = wrapper.run(**inputs)
            graph.replay()
            assert_cute_dsl_moe_bits(captured, exact)
            limit.fill_(0.7)
            graph.replay()
            changed = _compute_moe_quant_mode_reference(
                tensors,
                "w4a4",
                swap_ab=True,
                activation_type=activation_type,
                clamped_relu2_limit=limit,
            )
            assert_cute_dsl_moe_bits(captured, changed)
            assert not torch.equal(exact, changed)

    def test_clamped_relu2_rejected_for_w4a16(self):
        """W4A16 has no ClampedRelu2 epilogue; the functional API rejects it
        before building the W4A16 runner."""
        from flashinfer import cute_dsl_fused_moe

        tensors = create_moe_tensors(
            num_tokens=8,
            hidden_size=256,
            intermediate_size=256,
            num_experts=4,
            num_local_experts=4,
            top_k=2,
            gated=False,
        )
        with pytest.raises(ValueError, match="not supported when quant_mode='w4a16'"):
            cute_dsl_fused_moe(
                x=tensors["x_bf16"],
                x_sf=None,
                token_selected_experts=tensors["token_selected_experts"],
                token_final_scales=tensors["token_final_scales"],
                w1_weight=tensors["w1_weight"],
                w1_weight_sf=tensors["w1_weight_sf"],
                w1_alpha=tensors["w1_alpha"],
                fc2_input_scale=None,
                w2_weight=tensors["w2_weight"],
                w2_weight_sf=tensors["w2_weight_sf"],
                w2_alpha=tensors["w2_alpha"],
                num_experts=4,
                top_k=2,
                activation_type=ActivationType.ClampedRelu2,
                quant_mode="w4a16",
                clamped_relu2_limit=torch.tensor(
                    [1.0], dtype=torch.float32, device="cuda"
                ),
            )

    @pytest.mark.parametrize(
        "quant_mode,use_per_token_activation", _MOE_QUANT_MODE_CASES
    )
    @pytest.mark.parametrize("swap_ab", [False, True])
    def test_geglu_tanh_accuracy(
        self, quant_mode: str, use_per_token_activation: bool, swap_ab: bool
    ):
        """Accuracy test for tanh-approximate GeGLU across quantization modes."""
        from flashinfer import cute_dsl_fused_moe

        activation_type = ActivationType.GegluTanh
        num_tokens, hidden_size, intermediate_size = 128, 256, 512
        num_experts, top_k = 256, 2

        tensors = create_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=top_k,
            gated=True,
            use_per_token_activation=use_per_token_activation,
            swap_ab=swap_ab,
        )
        api_inputs, reference_inputs = _prepare_moe_quant_mode_inputs(
            tensors, quant_mode
        )

        result = cute_dsl_fused_moe(
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            w1_weight=tensors["w1_weight"],
            w1_weight_sf=tensors["w1_weight_sf"],
            w1_alpha=tensors["w1_alpha"],
            w2_weight=tensors["w2_weight"],
            w2_weight_sf=tensors["w2_weight_sf"],
            w2_alpha=tensors["w2_alpha"],
            num_experts=num_experts,
            top_k=top_k,
            activation_type=activation_type,
            use_fused_finalize=_use_fused_finalize_for_quant_mode(quant_mode, swap_ab),
            quant_mode=quant_mode,
            swap_ab=swap_ab,
            **api_inputs,
        )

        ref_output = _compute_moe_quant_mode_reference(
            tensors,
            quant_mode,
            swap_ab=swap_ab,
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_tokens=num_tokens,
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation_type=activation_type,
            **reference_inputs,
        )

        swiglu_ref_output = _compute_moe_quant_mode_reference(
            tensors,
            quant_mode,
            swap_ab=swap_ab,
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_tokens=num_tokens,
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation_type=ActivationType.Swiglu,
            **reference_inputs,
        )

        _assert_moe_quant_mode_reference(result, ref_output, quant_mode, swap_ab)
        if quant_mode == "w4a16":
            assert not torch.equal(result, swiglu_ref_output)
        elif quant_mode == "w4a4":
            geglu_error = torch.mean(torch.abs(result.float() - ref_output)).item()
            swiglu_error = torch.mean(
                torch.abs(result.float() - swiglu_ref_output)
            ).item()
            assert geglu_error < swiglu_error, (
                f"GeGLU output is not closer to GeGLU reference ({geglu_error:.4f}) "
                f"than SwiGLU reference ({swiglu_error:.4f})"
            )
        else:
            raise ValueError(f"Unsupported test quant_mode {quant_mode!r}")

    @pytest.mark.parametrize(
        "quant_mode,use_per_token_activation", _MOE_QUANT_MODE_CASES
    )
    @pytest.mark.parametrize(
        "situ_beta,situ_linear_beta",
        [(1.75, None), (0.8, 1.5)],
        ids=["gate-clamp", "gate-and-up-clamp"],
    )
    @pytest.mark.parametrize("swap_ab", [False, True])
    def test_situ_accuracy(
        self,
        quant_mode: str,
        use_per_token_activation: bool,
        situ_beta: float,
        situ_linear_beta: float | None,
        swap_ab: bool,
    ):
        """Accuracy test for SiTU with optional smooth up-branch clamping."""
        from flashinfer import cute_dsl_fused_moe

        num_tokens, hidden_size, intermediate_size = 128, 256, 512
        num_experts, top_k = 256, 2

        tensors = create_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=top_k,
            gated=True,
            use_per_token_activation=use_per_token_activation,
            swap_ab=swap_ab,
        )
        api_inputs, reference_inputs = _prepare_moe_quant_mode_inputs(
            tensors, quant_mode
        )

        result = cute_dsl_fused_moe(
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            w1_weight=tensors["w1_weight"],
            w1_weight_sf=tensors["w1_weight_sf"],
            w1_alpha=tensors["w1_alpha"],
            w2_weight=tensors["w2_weight"],
            w2_weight_sf=tensors["w2_weight_sf"],
            w2_alpha=tensors["w2_alpha"],
            num_experts=num_experts,
            top_k=top_k,
            activation_type=ActivationType.Swiglu,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            use_fused_finalize=_use_fused_finalize_for_quant_mode(quant_mode, swap_ab),
            quant_mode=quant_mode,
            swap_ab=swap_ab,
            **api_inputs,
        )

        ref_output = _compute_moe_quant_mode_reference(
            tensors,
            quant_mode,
            swap_ab=swap_ab,
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_tokens=num_tokens,
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation_type=ActivationType.Swiglu,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
            **reference_inputs,
        )

        swiglu_ref_output = _compute_moe_quant_mode_reference(
            tensors,
            quant_mode,
            swap_ab=swap_ab,
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_tokens=num_tokens,
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation_type=ActivationType.Swiglu,
            **reference_inputs,
        )

        _assert_moe_quant_mode_reference(result, ref_output, quant_mode, swap_ab)
        if quant_mode == "w4a16":
            assert not torch.equal(result, swiglu_ref_output)
        elif quant_mode == "w4a4":
            situ_error = torch.mean(torch.abs(result.float() - ref_output)).item()
            swiglu_error = torch.mean(
                torch.abs(result.float() - swiglu_ref_output)
            ).item()
            assert situ_error < swiglu_error, (
                f"SiTU output is not closer to SiTU reference ({situ_error:.4f}) "
                f"than SwiGLU reference ({swiglu_error:.4f})"
            )
        else:
            raise ValueError(f"Unsupported test quant_mode {quant_mode!r}")

    @pytest.mark.parametrize("quant_mode", _MOE_QUANT_MODES)
    @pytest.mark.parametrize("swap_ab", [False, True])
    def test_with_autotune(self, quant_mode: str, swap_ab: bool):
        """Test functional API with autotune context."""
        if swap_ab and is_sm107():
            pytest.skip("swap_ab requires Blackwell SM100 or SM103")
        from flashinfer import autotune
        from flashinfer import cute_dsl_fused_moe
        from flashinfer.autotuner import AutoTuner

        num_tokens, hidden_size, intermediate_size = 256, 256, 512
        num_experts, top_k = 256, 2

        tensors = create_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=top_k,
            swap_ab=swap_ab,
        )
        api_inputs, _ = _prepare_moe_quant_mode_inputs(tensors, quant_mode)

        AutoTuner.get().clear_cache()
        with autotune(True):
            result = cute_dsl_fused_moe(
                token_selected_experts=tensors["token_selected_experts"],
                token_final_scales=tensors["token_final_scales"],
                w1_weight=tensors["w1_weight"],
                w1_weight_sf=tensors["w1_weight_sf"],
                w1_alpha=tensors["w1_alpha"],
                w2_weight=tensors["w2_weight"],
                w2_weight_sf=tensors["w2_weight_sf"],
                w2_alpha=tensors["w2_alpha"],
                num_experts=num_experts,
                top_k=top_k,
                activation_type=ActivationType.Swiglu,
                swiglu_alpha=1.702,
                swiglu_beta=1.0,
                swiglu_limit=7.0,
                use_fused_finalize=_use_fused_finalize_for_quant_mode(
                    quant_mode, swap_ab
                ),
                quant_mode=quant_mode,
                swap_ab=swap_ab,
                **api_inputs,
            )

        assert result.shape == (num_tokens, hidden_size)
        assert not torch.isnan(result).any()

        if quant_mode == "w4a16":
            reference = split_w4a16_reference_from_tensors(
                tensors,
                swap_ab=swap_ab,
                swiglu_alpha=1.702,
                swiglu_beta=1.0,
                swiglu_limit=7.0,
            )
            assert_w4a16_bits(result, reference)

    @pytest.mark.parametrize("quant_mode", _MOE_QUANT_MODES)
    @pytest.mark.parametrize(
        "swiglu_alpha,swiglu_beta,swiglu_limit",
        [(1.702, 1.0, 7.0), (1.702, 0.0, 0.1), (1.0, 1.0, 0.1)],
    )
    def test_swiglu_oai_accuracy(
        self,
        quant_mode: str,
        swiglu_alpha: float,
        swiglu_beta: float,
        swiglu_limit: float,
    ):
        """Accuracy test for the OAI SwiGLU epilogue variant."""
        from flashinfer import cute_dsl_fused_moe

        num_tokens, hidden_size, intermediate_size = 128, 256, 512
        num_experts, top_k = 256, 2

        tensors = create_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=top_k,
        )
        api_inputs, reference_inputs = _prepare_moe_quant_mode_inputs(
            tensors, quant_mode
        )

        result = cute_dsl_fused_moe(
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            w1_weight=tensors["w1_weight"],
            w1_weight_sf=tensors["w1_weight_sf"],
            w1_alpha=tensors["w1_alpha"],
            w2_weight=tensors["w2_weight"],
            w2_weight_sf=tensors["w2_weight_sf"],
            w2_alpha=tensors["w2_alpha"],
            num_experts=num_experts,
            top_k=top_k,
            activation_type=ActivationType.Swiglu,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            swiglu_limit=swiglu_limit,
            use_fused_finalize=_use_fused_finalize_for_quant_mode(quant_mode),
            quant_mode=quant_mode,
            **api_inputs,
        )

        ref_output = _compute_moe_quant_mode_reference(
            tensors,
            quant_mode,
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_tokens=num_tokens,
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation_type=ActivationType.Swiglu,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            swiglu_limit=swiglu_limit,
            **reference_inputs,
        )

        _assert_moe_quant_mode_reference(result, ref_output, quant_mode)

    @pytest.mark.parametrize("swiglu_limit", [0.05, 0.1])
    @pytest.mark.parametrize("quant_mode", _MOE_QUANT_MODES)
    def test_swiglu_limit_accuracy(self, quant_mode: str, swiglu_limit: float):
        """Accuracy test for plain SwiGLU with only a clamp limit (GLM-5.3)."""
        from flashinfer import cute_dsl_fused_moe

        num_tokens, hidden_size, intermediate_size = 128, 256, 512
        num_experts, top_k = 256, 2

        tensors = create_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=top_k,
        )
        api_inputs, reference_inputs = _prepare_moe_quant_mode_inputs(
            tensors, quant_mode
        )

        result = cute_dsl_fused_moe(
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            w1_weight=tensors["w1_weight"],
            w1_weight_sf=tensors["w1_weight_sf"],
            w1_alpha=tensors["w1_alpha"],
            w2_weight=tensors["w2_weight"],
            w2_weight_sf=tensors["w2_weight_sf"],
            w2_alpha=tensors["w2_alpha"],
            num_experts=num_experts,
            top_k=top_k,
            activation_type=ActivationType.Swiglu,
            swiglu_limit=swiglu_limit,
            use_fused_finalize=_use_fused_finalize_for_quant_mode(quant_mode),
            quant_mode=quant_mode,
            **api_inputs,
        )

        reference_kwargs = dict(
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_tokens=num_tokens,
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation_type=ActivationType.Swiglu,
            **reference_inputs,
        )
        ref_output = _compute_moe_quant_mode_reference(
            tensors, quant_mode, swiglu_limit=swiglu_limit, **reference_kwargs
        )
        unclamped_ref = _compute_moe_quant_mode_reference(
            tensors, quant_mode, **reference_kwargs
        )

        def rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
            return ((a.float() - b.float()).norm() / b.float().norm()).item()

        if quant_mode == "w4a16":
            assert not torch.equal(ref_output, unclamped_ref), "Clamp must bind"
            assert not torch.equal(result, unclamped_ref)
        elif quant_mode == "w4a4":
            # The outputs are small enough that check_accuracy's absolute floor
            # accepts an unclamped result, so also require the limit to bind and
            # the result to land far closer to the clamped reference.
            assert rel_err(ref_output, unclamped_ref) > 0.5
            assert rel_err(result, ref_output) < 0.5 * rel_err(result, unclamped_ref)
        else:
            raise ValueError(f"Unsupported test quant_mode {quant_mode!r}")

        _assert_moe_quant_mode_reference(result, ref_output, quant_mode)


# =============================================================================
# Test Class: Wrapper API (CuteDslMoEWrapper)
# =============================================================================


@cute_dsl_available
@sm10x_required
class TestCuteDslMoEWrapper:
    """Tests for the wrapper API: CuteDslMoEWrapper."""

    pytestmark = _requires_dsl_arch

    def test_main_and_aux_streams(self, monkeypatch):
        """Resolve the main stream per call and zero on the auxiliary stream."""
        from flashinfer import CuteDslMoEWrapper
        from flashinfer.fused_moe.cute_dsl import fused_moe

        config = dict(num_experts=256, top_k=2, hidden_size=256, intermediate_size=512)
        moe = CuteDslMoEWrapper(**config, use_cuda_graph=True, quant_mode="w4a4")
        tensors = create_moe_tensors(**config, num_tokens=16, num_local_experts=256)
        kwargs, _ = _prepare_moe_quant_mode_inputs(tensors, "w4a4")
        for key in (
            "token_selected_experts",
            "token_final_scales",
            "w1_weight",
            "w1_weight_sf",
            "w1_alpha",
            "w2_weight",
            "w2_weight_sf",
            "w2_alpha",
        ):
            kwargs[key] = tensors[key]
        from flashinfer.fused_moe.cute_dsl.tuner import (
            DEFAULT_BLACKWELL_MOE_TACTIC,
            DEFAULT_RUBIN_MOE_TACTIC,
        )

        tactic = (
            DEFAULT_RUBIN_MOE_TACTIC if is_sm107() else DEFAULT_BLACKWELL_MOE_TACTIC
        )
        launches = []

        def trace(name):
            launch = getattr(fused_moe, name)

            def wrapped(*args, **kw):
                launches.append((name, kw["_main_stream"]))
                return launch(*args, **kw)

            monkeypatch.setattr(fused_moe, name, wrapped)

        stages = (
            "moe_sort",
            "blockscaled_contiguous_gather_grouped_gemm_act_fusion",
            "blockscaled_contiguous_grouped_gemm_finalize_fusion",
        )
        for name in stages:
            trace(name)

        original = fused_moe._moe_output_memset_on_stream
        seen = []

        def observe(x, ptr):
            seen.append((torch.cuda.current_stream().cuda_stream, ptr))
            return original(x, ptr)

        monkeypatch.setattr(fused_moe, "_moe_output_memset_on_stream", observe)
        owner = torch.cuda.Stream()
        streams = [
            torch.cuda.default_stream(),
            torch.cuda.Stream(),
            torch.cuda.ExternalStream(owner.cuda_stream),
        ]
        torch.cuda.synchronize()
        outputs = []
        for stream in streams:
            with torch.cuda.stream(stream):
                launches.clear()
                outputs.append(moe.run(**kwargs, tactic=tactic))
                assert tuple(name for name, _ in launches) == stages
                main = launches[0][1]
                assert main == stream
                assert all(s is main for _, s in launches)
                assert torch.cuda.current_stream() == stream
        torch.cuda.synchronize()
        assert seen == [(s.cuda_stream, moe._aux_stream.cuda_stream) for s in streams]
        for output in outputs[1:]:
            _assert_moe_quant_mode_reference(output, outputs[0], "w4a4")

    @pytest.mark.parametrize("num_tokens", [128, 256, 512])
    @pytest.mark.parametrize(
        "quant_mode,use_per_token_activation,use_fused_finalize,swap_ab",
        _MOE_QUANT_FINALIZE_CASES,
    )
    @pytest.mark.parametrize("top_k", [2, 8])
    @pytest.mark.parametrize("num_experts", [256, 384])
    def test_wrapper_accuracy(
        self,
        num_tokens: int,
        top_k: int,
        num_experts: int,
        use_fused_finalize: bool,
        quant_mode: str,
        use_per_token_activation: bool,
        swap_ab: bool,
    ):
        """Accuracy test for wrapper API."""
        from flashinfer import CuteDslMoEWrapper

        hidden_size, intermediate_size = 256, 512

        tensors = create_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=top_k,
            use_per_token_activation=use_per_token_activation,
            swap_ab=swap_ab,
        )
        api_inputs, reference_inputs = _prepare_moe_quant_mode_inputs(
            tensors, quant_mode
        )

        # Create wrapper WITHOUT CUDA graph
        moe = CuteDslMoEWrapper(
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            use_cuda_graph=False,
            use_fused_finalize=use_fused_finalize,
            quant_mode=quant_mode,
            swap_ab=swap_ab,
        )

        result = moe.run(
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            w1_weight=tensors["w1_weight"],
            w1_weight_sf=tensors["w1_weight_sf"],
            w1_alpha=tensors["w1_alpha"],
            w2_weight=tensors["w2_weight"],
            w2_weight_sf=tensors["w2_weight_sf"],
            w2_alpha=tensors["w2_alpha"],
            **api_inputs,
        )

        assert result.shape == (num_tokens, hidden_size)
        assert not torch.isnan(result).any()
        assert not torch.isinf(result).any()

        ref_output = _compute_moe_quant_mode_reference(
            tensors,
            quant_mode,
            swap_ab=swap_ab,
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_tokens=num_tokens,
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            **reference_inputs,
        )

        _assert_moe_quant_mode_reference(result, ref_output, quant_mode, swap_ab)

    @pytest.mark.parametrize("quant_mode", _MOE_QUANT_MODES)
    def test_wrapper_swiglu_oai_accuracy(self, quant_mode: str):
        """Accuracy test for wrapper API with OAI SwiGLU."""
        from flashinfer import CuteDslMoEWrapper

        num_tokens, hidden_size, intermediate_size = 128, 256, 512
        num_experts, top_k = 256, 2

        tensors = create_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=top_k,
        )
        api_inputs, reference_inputs = _prepare_moe_quant_mode_inputs(
            tensors, quant_mode
        )

        moe = CuteDslMoEWrapper(
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            use_cuda_graph=False,
            activation_type=ActivationType.Swiglu,
            swiglu_alpha=1.702,
            swiglu_beta=1.0,
            swiglu_limit=7.0,
            use_fused_finalize=_use_fused_finalize_for_quant_mode(quant_mode),
            quant_mode=quant_mode,
        )

        result = moe.run(
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            w1_weight=tensors["w1_weight"],
            w1_weight_sf=tensors["w1_weight_sf"],
            w1_alpha=tensors["w1_alpha"],
            w2_weight=tensors["w2_weight"],
            w2_weight_sf=tensors["w2_weight_sf"],
            w2_alpha=tensors["w2_alpha"],
            **api_inputs,
        )

        ref_output = _compute_moe_quant_mode_reference(
            tensors,
            quant_mode,
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_tokens=num_tokens,
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation_type=ActivationType.Swiglu,
            swiglu_alpha=1.702,
            swiglu_beta=1.0,
            swiglu_limit=7.0,
            **reference_inputs,
        )

        _assert_moe_quant_mode_reference(result, ref_output, quant_mode)

    @pytest.mark.parametrize(
        "quant_mode,use_per_token_activation,use_fused_finalize,swap_ab",
        _MOE_QUANT_FINALIZE_CASES,
    )
    @pytest.mark.parametrize("num_tokens", [64, 128, 256])
    @pytest.mark.parametrize("num_experts", [256, 384])
    def test_wrapper_cuda_graph(
        self,
        num_tokens: int,
        num_experts: int,
        quant_mode: str,
        use_per_token_activation: bool,
        use_fused_finalize: bool,
        swap_ab: bool,
    ):
        """Test wrapper API with CUDA graph capture and replay."""
        from flashinfer import CuteDslMoEWrapper

        hidden_size, intermediate_size = 256, 512
        top_k = 2

        tensors = create_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=top_k,
            use_per_token_activation=use_per_token_activation,
            swap_ab=swap_ab,
        )
        api_inputs, reference_inputs = _prepare_moe_quant_mode_inputs(
            tensors, quant_mode
        )

        # Create wrapper WITH CUDA graph
        moe = CuteDslMoEWrapper(
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            use_cuda_graph=True,
            max_num_tokens=num_tokens,
            activation_type=ActivationType.Swiglu,
            swiglu_alpha=1.702,
            swiglu_beta=1.0,
            swiglu_limit=7.0,
            use_fused_finalize=use_fused_finalize,
            quant_mode=quant_mode,
            swap_ab=swap_ab,
        )

        # Warmup
        for _ in range(3):
            moe.run(
                token_selected_experts=tensors["token_selected_experts"],
                token_final_scales=tensors["token_final_scales"],
                w1_weight=tensors["w1_weight"],
                w1_weight_sf=tensors["w1_weight_sf"],
                w1_alpha=tensors["w1_alpha"],
                w2_weight=tensors["w2_weight"],
                w2_weight_sf=tensors["w2_weight_sf"],
                w2_alpha=tensors["w2_alpha"],
                **api_inputs,
            )
        torch.cuda.synchronize()

        # Capture CUDA graph
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            output = moe.run(
                token_selected_experts=tensors["token_selected_experts"],
                token_final_scales=tensors["token_final_scales"],
                w1_weight=tensors["w1_weight"],
                w1_weight_sf=tensors["w1_weight_sf"],
                w1_alpha=tensors["w1_alpha"],
                w2_weight=tensors["w2_weight"],
                w2_weight_sf=tensors["w2_weight_sf"],
                w2_alpha=tensors["w2_alpha"],
                **api_inputs,
            )
        torch.cuda.synchronize()

        # Note: CUDA graph capture doesn't execute - output may be zeros here
        # Actual execution happens during replay
        assert output.shape == (num_tokens, hidden_size)

        # First replay to get actual output
        g.replay()
        torch.cuda.synchronize()

        # Verify output is valid after first replay
        assert not torch.isnan(output).any(), "NaN after first replay"
        assert not (output == 0).all(), "All zeros after first replay"

        results = []
        for _ in range(3):
            g.replay()
            torch.cuda.synchronize()
            results.append(output.clone())

        for i in range(1, len(results)):
            if quant_mode == "w4a16":
                assert_w4a16_bits(results[0], results[i])
            elif quant_mode == "w4a4":
                if use_fused_finalize:
                    max_diff = (results[0] - results[i]).abs().max().item()
                    assert max_diff < 0.5, (
                        f"Replay {i} differs too much: max_diff={max_diff}"
                    )
                elif swap_ab:
                    assert_cute_dsl_moe_bits(results[0], results[i])
                else:
                    assert torch.equal(results[0], results[i]), f"Replay {i} differs"
            else:
                raise ValueError(f"Unsupported test quant_mode {quant_mode!r}")

        # Verify accuracy
        ref_output = _compute_moe_quant_mode_reference(
            tensors,
            quant_mode,
            swap_ab=swap_ab,
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_tokens=num_tokens,
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation_type=ActivationType.Swiglu,
            swiglu_alpha=1.702,
            swiglu_beta=1.0,
            swiglu_limit=7.0,
            **reference_inputs,
        )

        _assert_moe_quant_mode_reference(results[0], ref_output, quant_mode, swap_ab)

    @pytest.mark.parametrize("quant_mode", _MOE_QUANT_MODES)
    @pytest.mark.parametrize(
        "activation_type,situ_beta,situ_linear_beta",
        [
            pytest.param(ActivationType.Swiglu, None, None, id="swiglu"),
            pytest.param(ActivationType.Swiglu, 1.0, 1.5, id="situ"),
            pytest.param(ActivationType.GegluTanh, None, None, id="geglu-tanh"),
            pytest.param(ActivationType.Relu2, None, None, id="relu2"),
        ],
    )
    def test_wrapper_with_autotune(
        self,
        activation_type: ActivationType,
        situ_beta: float | None,
        situ_linear_beta: float | None,
        quant_mode: str,
    ):
        """Test wrapper API with autotune context."""
        from flashinfer import autotune
        from flashinfer import CuteDslMoEWrapper

        _, gated = normalize_cute_dsl_moe_activation_type(activation_type)
        num_tokens, hidden_size, intermediate_size = 256, 256, 512
        num_experts, top_k = 256, 2

        tensors = create_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=top_k,
            gated=gated,
        )
        api_inputs, reference_inputs = _prepare_moe_quant_mode_inputs(
            tensors, quant_mode
        )

        moe = CuteDslMoEWrapper(
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            use_cuda_graph=False,
            activation_type=activation_type,
            use_fused_finalize=_use_fused_finalize_for_quant_mode(quant_mode),
            quant_mode=quant_mode,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
        )

        with autotune(True):
            result = moe.run(
                token_selected_experts=tensors["token_selected_experts"],
                token_final_scales=tensors["token_final_scales"],
                w1_weight=tensors["w1_weight"],
                w1_weight_sf=tensors["w1_weight_sf"],
                w1_alpha=tensors["w1_alpha"],
                w2_weight=tensors["w2_weight"],
                w2_weight_sf=tensors["w2_weight_sf"],
                w2_alpha=tensors["w2_alpha"],
                **api_inputs,
            )

        assert result.shape == (num_tokens, hidden_size)
        assert not torch.isnan(result).any()

        ref_output = _compute_moe_quant_mode_reference(
            tensors,
            quant_mode,
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_tokens=num_tokens,
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation_type=activation_type,
            **reference_inputs,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
        )

        _assert_moe_quant_mode_reference(result, ref_output, quant_mode)

    @pytest.mark.parametrize("quant_mode", ["w4a4", "w4a16"])
    def test_wrapper_swap_ab_with_autotune(self, quant_mode: str):
        """Test SwapAB wrapper API with autotune (CUDA-graph cold-L2 replay)."""
        if is_sm107():
            pytest.skip("swap_ab requires Blackwell SM100 or SM103")
        from flashinfer import CuteDslMoEWrapper, autotune
        from flashinfer.autotuner import AutoTuner

        num_tokens, hidden_size, intermediate_size = 256, 256, 512
        num_experts, top_k = 256, 2

        tensors = create_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=top_k,
            swap_ab=True,
        )
        api_inputs, reference_inputs = _prepare_moe_quant_mode_inputs(
            tensors, quant_mode
        )

        moe = CuteDslMoEWrapper(
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            use_cuda_graph=False,
            activation_type=ActivationType.Swiglu,
            swiglu_alpha=1.702,
            swiglu_beta=1.0,
            swiglu_limit=7.0,
            use_fused_finalize=_use_fused_finalize_for_quant_mode(
                quant_mode, swap_ab=True
            ),
            quant_mode=quant_mode,
            swap_ab=True,
        )
        runner = moe._w4a16_runner if quant_mode == "w4a16" else moe._runner
        assert runner is not None
        assert runner.use_cuda_graph
        assert runner.tuning_config.use_cuda_graph

        AutoTuner.get().clear_cache()
        with autotune(True):
            result = moe.run(
                token_selected_experts=tensors["token_selected_experts"],
                token_final_scales=tensors["token_final_scales"],
                w1_weight=tensors["w1_weight"],
                w1_weight_sf=tensors["w1_weight_sf"],
                w1_alpha=tensors["w1_alpha"],
                w2_weight=tensors["w2_weight"],
                w2_weight_sf=tensors["w2_weight_sf"],
                w2_alpha=tensors["w2_alpha"],
                **api_inputs,
            )

        assert result.shape == (num_tokens, hidden_size)
        assert not torch.isnan(result).any()

        ref_output = _compute_moe_quant_mode_reference(
            tensors,
            quant_mode,
            swap_ab=True,
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_tokens=num_tokens,
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation_type=ActivationType.Swiglu,
            swiglu_alpha=1.702,
            swiglu_beta=1.0,
            swiglu_limit=7.0,
            **reference_inputs,
        )

        _assert_moe_quant_mode_reference(result, ref_output, quant_mode, swap_ab=True)

    def test_cuda_graph_wrapper_lifetime_before_autotune(self):
        """Dropped CUDA graph wrappers should not wait for cyclic GC."""
        from flashinfer import autotune
        from flashinfer import CuteDslMoEWrapper

        hidden_size, intermediate_size = 256, 512
        num_experts, top_k = 256, 2
        target_num_tokens = 256

        def run_wrapper(moe, tensors):
            api_inputs, _ = _prepare_moe_quant_mode_inputs(tensors, "w4a4")
            return moe.run(
                token_selected_experts=tensors["token_selected_experts"],
                token_final_scales=tensors["token_final_scales"],
                w1_weight=tensors["w1_weight"],
                w1_weight_sf=tensors["w1_weight_sf"],
                w1_alpha=tensors["w1_alpha"],
                w2_weight=tensors["w2_weight"],
                w2_weight_sf=tensors["w2_weight_sf"],
                w2_alpha=tensors["w2_alpha"],
                **api_inputs,
            )

        def warmup_and_drop_cuda_graph_wrapper():
            tensors = create_moe_tensors(
                num_tokens=64,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                num_experts=num_experts,
                num_local_experts=num_experts,
                top_k=top_k,
            )
            moe = CuteDslMoEWrapper(
                num_experts=num_experts,
                top_k=top_k,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                use_cuda_graph=True,
                max_num_tokens=64,
            )
            ref = weakref.ref(moe)
            finalized = []
            weakref.finalize(moe, lambda: finalized.append(True))

            for _ in range(3):
                result = run_wrapper(moe, tensors)
            torch.cuda.synchronize()
            assert not torch.isnan(result).any()
            return ref, finalized

        gc_was_enabled = gc.isenabled()
        gc.disable()
        try:
            wrapper_ref, finalized = warmup_and_drop_cuda_graph_wrapper()
            assert wrapper_ref() is None
            assert finalized == [True]
        finally:
            if gc_was_enabled:
                gc.enable()

        tensors = create_moe_tensors(
            num_tokens=target_num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=top_k,
        )
        moe = CuteDslMoEWrapper(
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            use_cuda_graph=False,
        )

        with autotune(True):
            result = run_wrapper(moe, tensors)
        torch.cuda.synchronize()

        assert result.shape == (target_num_tokens, hidden_size)
        assert not torch.isnan(result).any()

    def test_cuda_graph_wrapper_lifetime_after_autotune(self):
        """Dropped CUDA graph wrappers should not wait for cyclic GC,
        even after autotune profiling has populated the autotuner cache."""
        from flashinfer import autotune
        from flashinfer import CuteDslMoEWrapper
        from flashinfer.autotuner import AutoTuner

        hidden_size, intermediate_size = 256, 512
        num_experts, top_k = 256, 2

        def run_wrapper(moe, tensors):
            api_inputs, _ = _prepare_moe_quant_mode_inputs(tensors, "w4a4")
            return moe.run(
                token_selected_experts=tensors["token_selected_experts"],
                token_final_scales=tensors["token_final_scales"],
                w1_weight=tensors["w1_weight"],
                w1_weight_sf=tensors["w1_weight_sf"],
                w1_alpha=tensors["w1_alpha"],
                w2_weight=tensors["w2_weight"],
                w2_weight_sf=tensors["w2_weight_sf"],
                w2_alpha=tensors["w2_alpha"],
                **api_inputs,
            )

        def autotune_and_drop_cuda_graph_wrapper():
            tensors = create_moe_tensors(
                num_tokens=64,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                num_experts=num_experts,
                num_local_experts=num_experts,
                top_k=top_k,
            )
            moe = CuteDslMoEWrapper(
                num_experts=num_experts,
                top_k=top_k,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                use_cuda_graph=True,
                max_num_tokens=64,
            )
            ref = weakref.ref(moe)
            finalized = []
            weakref.finalize(moe, lambda: finalized.append(True))

            # Clear the autotuner cache so this test forces a profile pass.
            # Otherwise a prior test in the same process may have populated
            # a matching cache entry and `autotune(True)` would take the
            # cache-hit path, skipping the runner-wrapper profiling
            # interaction this test is meant to exercise.
            autotuner = AutoTuner.get()
            autotuner.clear_cache()

            with autotune(True):
                result = run_wrapper(moe, tensors)
            torch.cuda.synchronize()
            assert not torch.isnan(result).any()
            # Confirm profiling actually ran for this custom op. Cache keys
            # are ProfilingCacheKey instances; see AutoTuner._get_cache_key
            # in flashinfer/autotuner/autotuner.py.
            assert any(
                k.custom_op == "CuteDslMoEWrapper::run::w4a4::Swiglu"
                for k in autotuner.profiling_cache
            ), "autotune(True) did not populate a CuteDslMoEWrapper::run cache entry"
            return ref, finalized

        gc_was_enabled = gc.isenabled()
        gc.disable()
        try:
            wrapper_ref, finalized = autotune_and_drop_cuda_graph_wrapper()
            assert wrapper_ref() is None
            assert finalized == [True]
        finally:
            if gc_was_enabled:
                gc.enable()


# =============================================================================
# Test Class: API Consistency
# =============================================================================


@cute_dsl_available
@sm10x_required
class TestApiConsistency:
    """Tests verifying consistency between functional and wrapper APIs."""

    pytestmark = _requires_dsl_arch

    @pytest.mark.parametrize("quant_mode", _MOE_QUANT_MODES)
    def test_functional_vs_wrapper_output(self, quant_mode: str):
        """Verify functional and wrapper APIs produce the same output."""
        from flashinfer import (
            CuteDslMoEWrapper,
            cute_dsl_fused_moe,
            cute_dsl_fused_moe_nvfp4,
        )

        num_tokens, hidden_size, intermediate_size = 128, 256, 512
        num_experts, top_k = 256, 2

        tensors = create_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=top_k,
        )
        api_inputs, _ = _prepare_moe_quant_mode_inputs(tensors, quant_mode)

        # Functional API
        functional_inputs = dict(
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            w1_weight=tensors["w1_weight"],
            w1_weight_sf=tensors["w1_weight_sf"],
            w1_alpha=tensors["w1_alpha"],
            w2_weight=tensors["w2_weight"],
            w2_weight_sf=tensors["w2_weight_sf"],
            w2_alpha=tensors["w2_alpha"],
            num_experts=num_experts,
            top_k=top_k,
            **api_inputs,
        )
        result_functional = cute_dsl_fused_moe(
            **functional_inputs,
            use_fused_finalize=_use_fused_finalize_for_quant_mode(quant_mode),
            quant_mode=quant_mode,
        )
        if quant_mode == "w4a4":
            with pytest.warns(DeprecationWarning, match="cute_dsl_fused_moe_nvfp4"):
                deprecated = cute_dsl_fused_moe_nvfp4(**functional_inputs)
            torch.testing.assert_close(result_functional, deprecated)

        # Wrapper API
        moe = CuteDslMoEWrapper(
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            use_cuda_graph=False,
            use_fused_finalize=_use_fused_finalize_for_quant_mode(quant_mode),
            quant_mode=quant_mode,
        )

        result_wrapper = moe.run(
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            w1_weight=tensors["w1_weight"],
            w1_weight_sf=tensors["w1_weight_sf"],
            w1_alpha=tensors["w1_alpha"],
            w2_weight=tensors["w2_weight"],
            w2_weight_sf=tensors["w2_weight_sf"],
            w2_alpha=tensors["w2_alpha"],
            **api_inputs,
        )

        # Both should produce valid outputs
        assert result_functional.shape == result_wrapper.shape
        assert not torch.isnan(result_functional).any()
        assert not torch.isnan(result_wrapper).any()

        if quant_mode == "w4a16":
            reference = split_w4a16_reference_from_tensors(tensors)
            assert_w4a16_bits(result_functional, reference)
            assert_w4a16_bits(result_wrapper, reference)
            assert_w4a16_bits(result_functional, result_wrapper)
        elif quant_mode == "w4a4":
            # Outputs may differ slightly because the APIs can autotune
            # different paths, but must remain within FP4 tolerance.
            diff = (result_functional - result_wrapper).abs()
            max_diff = diff.max().item()
            assert max_diff < 1e-3, f"Max diff between APIs: {max_diff}"
        else:
            raise ValueError(f"Unsupported test quant_mode {quant_mode!r}")


# =============================================================================
# Test Class: Expert Parallelism
# =============================================================================


@cute_dsl_available
@sm10x_required
class TestExpertParallelism:
    """Tests for expert parallelism (EP) configurations."""

    pytestmark = _requires_dsl_arch

    @pytest.mark.parametrize("ep_size", [1, 8, 32])
    @pytest.mark.parametrize("ep_rank", [0, -1])  # -1 means last rank
    @pytest.mark.parametrize("quant_mode", _MOE_QUANT_MODES)
    def test_wrapper_with_ep(self, ep_size: int, ep_rank: int, quant_mode: str):
        """Test wrapper API with expert parallelism and numerical accuracy.

        Tests different EP ranks to ensure local_expert_offset handling is correct.
        ep_rank=-1 is converted to the last rank (ep_size-1) to test non-zero offsets.
        """
        from flashinfer import CuteDslMoEWrapper

        # Convert -1 to last rank
        if ep_rank == -1:
            ep_rank = ep_size - 1

        num_tokens, hidden_size, intermediate_size = 256, 256, 512
        num_experts, top_k = 256, 8
        num_local_experts = num_experts // ep_size
        local_expert_offset = ep_rank * num_local_experts

        tensors = create_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_local_experts,
            top_k=top_k,
        )
        api_inputs, reference_inputs = _prepare_moe_quant_mode_inputs(
            tensors, quant_mode
        )

        # Keep original routing - the kernel should handle filtering
        # based on local_expert_offset and num_local_experts
        token_selected_experts = tensors["token_selected_experts"].clone()

        moe = CuteDslMoEWrapper(
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_local_experts=num_local_experts,
            local_expert_offset=local_expert_offset,
            use_fused_finalize=_use_fused_finalize_for_quant_mode(quant_mode),
            quant_mode=quant_mode,
        )

        result = moe.run(
            token_selected_experts=token_selected_experts,
            token_final_scales=tensors["token_final_scales"],
            w1_weight=tensors["w1_weight"],
            w1_weight_sf=tensors["w1_weight_sf"],
            w1_alpha=tensors["w1_alpha"],
            w2_weight=tensors["w2_weight"],
            w2_weight_sf=tensors["w2_weight_sf"],
            w2_alpha=tensors["w2_alpha"],
            **api_inputs,
        )

        assert result.shape == (num_tokens, hidden_size)
        assert not torch.isnan(result).any()
        assert not torch.isinf(result).any()

        # Numerical accuracy verification against reference
        ref_output = _compute_moe_quant_mode_reference(
            tensors,
            quant_mode,
            token_selected_experts=token_selected_experts,
            token_final_scales=tensors["token_final_scales"],
            num_tokens=num_tokens,
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_local_experts=num_local_experts,
            local_expert_offset=local_expert_offset,
            **reference_inputs,
        )

        _assert_moe_quant_mode_reference(result, ref_output, quant_mode)

    @pytest.mark.parametrize(
        "quant_mode,use_per_token_activation,use_fused_finalize,swap_ab",
        _MOE_QUANT_FINALIZE_CASES,
    )
    @pytest.mark.parametrize("ep_size", [8])
    def test_functional_with_ep(
        self,
        ep_size: int,
        quant_mode: str,
        use_per_token_activation: bool,
        use_fused_finalize: bool,
        swap_ab: bool,
    ):
        """Test functional API with expert parallelism and numerical accuracy."""
        from flashinfer import cute_dsl_fused_moe

        # Test middle rank to ensure offset handling works
        ep_rank = ep_size // 2

        num_tokens, hidden_size, intermediate_size = 256, 256, 512
        num_experts, top_k = 256, 8
        num_local_experts = num_experts // ep_size
        local_expert_offset = ep_rank * num_local_experts

        tensors = create_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_local_experts,
            top_k=top_k,
            use_per_token_activation=use_per_token_activation,
            swap_ab=swap_ab,
        )
        api_inputs, reference_inputs = _prepare_moe_quant_mode_inputs(
            tensors, quant_mode
        )

        result = cute_dsl_fused_moe(
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            w1_weight=tensors["w1_weight"],
            w1_weight_sf=tensors["w1_weight_sf"],
            w1_alpha=tensors["w1_alpha"],
            w2_weight=tensors["w2_weight"],
            w2_weight_sf=tensors["w2_weight_sf"],
            w2_alpha=tensors["w2_alpha"],
            num_experts=num_experts,
            top_k=top_k,
            num_local_experts=num_local_experts,
            local_expert_offset=local_expert_offset,
            use_fused_finalize=use_fused_finalize,
            quant_mode=quant_mode,
            swap_ab=swap_ab,
            **api_inputs,
        )

        assert result.shape == (num_tokens, hidden_size)
        assert not torch.isnan(result).any()
        assert not torch.isinf(result).any()

        # Numerical accuracy verification
        ref_output = _compute_moe_quant_mode_reference(
            tensors,
            quant_mode,
            swap_ab=swap_ab,
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_tokens=num_tokens,
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_local_experts=num_local_experts,
            local_expert_offset=local_expert_offset,
            **reference_inputs,
        )

        _assert_moe_quant_mode_reference(result, ref_output, quant_mode, swap_ab)


# =============================================================================
# Test Class: moe_sort buffer-init invariants (poisoning)
# =============================================================================


@cute_dsl_available
@sm10x_required
class TestMoeSortBufferInitPoisoned:
    """Validate the invariant that the routing kernel writes every
    output entry that downstream code reads, by pre-poisoning the
    ``moe_sort`` output buffers with a sentinel value before invoking
    the MoE pipeline.

    The ``moe_sort`` wrapper in ``moe_utils.py`` allocates its output
    buffers via ``torch.empty(...)`` and relies on the routing kernel
    (``runPostTopKPipeline`` in ``trtllm_fused_moe_routing_common.cu``)
    to write every entry that any downstream kernel reads — including
    writing ``-1`` to masked slots of ``expanded_idx_to_permuted_idx``
    at EP > 1, and writing valid permuted indices to all unmasked
    slots. If the kernel is ever changed to skip an entry that
    downstream consumes, the uninitialized memory (or here, the
    sentinel) will leak through and produce dramatic numerical
    divergence — NaN/Inf via OOB index reads, or ``atomic-add`` into
    wildly wrong output rows.

    EP=32 specifically stresses the masked-position case for
    ``expanded_idx_to_permuted_idx``: with ``num_experts=256``,
    ``num_local_experts=8``, ``top_k=8`` only ~3.125% of expanded slots
    have their expert on this rank, so ~96% of the buffer must be
    written as ``-1`` by the kernel. If the kernel ever stops writing
    masked slots, this test catches it.

    ``_moe_core_impl`` accepts an external ``moe_sort_buffers`` dict
    for callers who want to manage their own routing-output buffers.
    The test allocates the dict via ``allocate_moe_sort_buffers``,
    fills it with the poison sentinel, and drives the full
    routing+gemm pipeline through ``_moe_core_impl`` directly.
    """

    pytestmark = _requires_dsl_arch

    @pytest.mark.parametrize(
        "ep_size,num_tokens",
        [
            (1, 256),
            (8, 256),
            (16, 256),
            (32, 256),
            # High-N case exercises the `num_tokens > 1024` branch in
            # ``moe_sort`` where ``expert_counts`` is allocated per-call
            # via ``torch.empty`` and the vendored kernel relies on
            # ``launchInitExpertCounts`` to zero it before reading. No
            # other test in this suite exercises that branch — without
            # this case a future regression in the kernel-side init
            # would slip past CI.
            (8, 1280),
        ],
    )
    def test_wrapper_with_poisoned_moe_sort_buffers(
        self, ep_size: int, num_tokens: int
    ):
        """Pre-poison all six moe_sort output buffers with a sentinel
        before invoking the MoE pipeline; verify output is well-formed
        and (at low N) matches the eager reference within tolerance.

        The high-N case (``num_tokens > 1024``) skips the
        ``compute_reference_moe_fp4`` comparison because that
        reference is ``O(num_tokens × top_k)`` Python iterations with
        ``.item()`` syncs and dominates CI runtime. The shape +
        NaN/Inf + non-zero-fraction assertions still run and are
        what the poisoning-detection logic actually relies on; the
        reference comparison is supplementary.
        """
        from flashinfer.fused_moe.cute_dsl.fused_moe import _moe_core_impl
        from flashinfer.fused_moe.cute_dsl.moe_utils import (
            allocate_moe_sort_buffers,
        )

        hidden_size, intermediate_size = 256, 512
        num_experts, top_k = 256, 8
        num_local_experts = num_experts // ep_size
        local_expert_offset = 0  # rank 0; offset > 0 covered by TestExpertParallelism

        tensors = create_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_local_experts,
            top_k=top_k,
        )

        # Allocate the moe_sort outputs externally so we can poison them
        # before invoking the kernel. ``_moe_core_impl`` accepts a
        # ``moe_sort_buffers`` dict that flows through to ``moe_sort`` via
        # **kwargs, taking the place of its internal ``torch.empty`` calls.
        tile_size = 128  # default tactic for _moe_core_impl
        moe_sort_buffers = allocate_moe_sort_buffers(
            num_tokens=num_tokens,
            num_experts=num_experts,
            top_k=top_k,
            num_local_experts=num_local_experts,
            tile_tokens_dim=tile_size,
            device="cuda",
        )

        # Defensive guard: if a future refactor renames or restructures the
        # buffer dict returned by ``allocate_moe_sort_buffers``, the
        # poisoning loop below would silently iterate over zero items and
        # the test would pass without exercising the kernel-write
        # invariant. Fail loudly in that case.
        assert moe_sort_buffers and len(moe_sort_buffers) > 0, (
            "``allocate_moe_sort_buffers`` no longer returns a non-empty "
            "dict; the poisoning loop would be a no-op. Update this test "
            "to target the new buffer-allocation API."
        )

        # Sentinel: a non-zero, non-(-1), out-of-valid-index-range int32.
        # If the kernel writes every entry that downstream reads, none of
        # these sentinels survive into gemm2 finalize. If any do, gemm2's
        # atomic-add will scatter into wildly wrong output rows, producing
        # NaN/Inf or massive numerical divergence.
        POISON = 0x7FFFFFFE
        for buf in moe_sort_buffers.values():
            buf.fill_(POISON)

        result = _moe_core_impl(
            x=tensors["x"],
            x_sf=tensors["x_sf"],
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            w1_weight=tensors["w1_weight"],
            w1_weight_sf=tensors["w1_weight_sf"],
            w1_alpha=tensors["w1_alpha"],
            fc2_input_scale=tensors["fc2_input_scale"],
            w2_weight=tensors["w2_weight"],
            w2_weight_sf=tensors["w2_weight_sf"],
            w2_alpha=tensors["w2_alpha"],
            num_experts=num_experts,
            top_k=top_k,
            num_local_experts=num_local_experts,
            local_expert_offset=local_expert_offset,
            tile_size=tile_size,
            moe_sort_buffers=moe_sort_buffers,
            output_dtype=torch.bfloat16,
        )

        assert result.shape == (num_tokens, hidden_size)
        assert not torch.isnan(result).any(), (
            f"ep_size={ep_size}, num_tokens={num_tokens}: NaNs in output "
            f"after running with poisoned moe_sort buffers — strong "
            f"indication that the routing kernel left sentinel values "
            f"in positions that downstream gemm2 finalize reads, causing "
            f"OOB / garbage-index atomic-adds. The invariant that the "
            f"kernel writes every consumed entry has been violated."
        )
        assert not torch.isinf(result).any(), (
            f"ep_size={ep_size}, num_tokens={num_tokens}: Infs in output "
            f"after running with poisoned moe_sort buffers — same failure "
            f"mode as NaN; kernel left sentinels in consumed positions."
        )

        # Sanity: verify SOMETHING non-trivial actually got computed.
        # At EP=32 with 256 global experts and top_k=8, ~22% of tokens
        # have at least one local expert; the rest produce all-zero
        # output. If the kernel were silently broken and returned all
        # zeros, this check would catch it.
        nonzero_fraction = (result.abs() > 1e-3).float().mean().item()
        # Lower bound proportional to local-expert coverage at this EP
        # (probability that at least one of top_k selected experts is on
        # this rank). EP=1 → ~100%; EP=8 → most tokens covered;
        # EP=16 → ~40%+; EP=32 → ~20%+. Bounds set well below the real
        # fraction to absorb FP4 quantization producing legitimately
        # small (sub-threshold) outputs.
        min_expected_nonzero = {1: 0.5, 8: 0.3, 16: 0.15, 32: 0.05}[ep_size]
        assert nonzero_fraction >= min_expected_nonzero, (
            f"ep_size={ep_size}, num_tokens={num_tokens}: only "
            f"{nonzero_fraction * 100:.2f}% of output entries are "
            f"non-zero (expected at least "
            f"{min_expected_nonzero * 100:.0f}%) — kernel may not have "
            f"executed correctly with poisoned buffers."
        )

        # Reference comparison is supplementary to the NaN/Inf +
        # non-zero-fraction checks above. Skip at high N because
        # ``compute_reference_moe_fp4`` is ``O(num_tokens × top_k)``
        # Python iterations with ``.item()`` syncs, dominating CI
        # runtime per case. The poisoning-detection signal lives in
        # the assertions already executed.
        if num_tokens > 1024:
            return

        ref_output = compute_reference_moe_fp4(
            hidden_states=tensors["x_bf16"].float().cuda(),
            gemm1_weights=tensors["w1_weight_bf16"].float().cuda(),
            gemm2_weights=tensors["w2_weight_bf16"].float().cuda(),
            gemm1_alpha=tensors["w1_alpha"],
            gemm2_alpha=tensors["w2_alpha"],
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_tokens=num_tokens,
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            fc2_input_scale=tensors["fc2_input_scale"],
            num_local_experts=num_local_experts,
            local_expert_offset=local_expert_offset,
        )

        passed, percent_within, atol = check_accuracy(result, ref_output)
        assert passed, (
            f"ep_size={ep_size}, num_tokens={num_tokens}: poisoned-buffer "
            f"test failed: only {percent_within * 100:.2f}% within "
            f"tolerance (atol={atol:.4f}). The kernel left poison "
            f"sentinels in positions that downstream reads — the "
            f"invariant that the routing kernel writes every consumed "
            f"entry is violated, so a Python-side ``.fill_()`` / "
            f"``.zero_()`` init step is load-bearing at this EP."
        )


# =============================================================================
# Test Class: All Valid Tactics
# =============================================================================


@cute_dsl_available
@sm10x_required
class TestAllValidTactics:
    """Test that every tactic returned by get_valid_tactics produces correct output.

    For each problem configuration, gets the filtered list of valid tactics via
    can_implement checks, then runs CuteDslMoEWrapper with each tactic explicitly
    and verifies numerical accuracy against the reference implementation.
    """

    pytestmark = _requires_dsl_arch

    @pytest.mark.parametrize(
        "num_tokens,hidden_size,intermediate_size,num_experts,top_k",
        [
            (128, 256, 512, 256, 2),
            (256, 1024, 2048, 256, 8),
        ],
    )
    def test_all_tactics_accuracy(
        self,
        num_tokens: int,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int,
        top_k: int,
    ):
        """Verify every valid tactic produces correct output."""
        from flashinfer import CuteDslMoEWrapper

        num_local_experts = num_experts

        tensors = create_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_local_experts,
            top_k=top_k,
        )

        ref_output = compute_reference_moe_fp4(
            hidden_states=tensors["x_bf16"].float().cuda(),
            gemm1_weights=tensors["w1_weight_bf16"].float().cuda(),
            gemm2_weights=tensors["w2_weight_bf16"].float().cuda(),
            gemm1_alpha=tensors["w1_alpha"],
            gemm2_alpha=tensors["w2_alpha"],
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_tokens=num_tokens,
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            fc2_input_scale=tensors["fc2_input_scale"],
        )

        # Create wrapper without CUDA graph so we can freely try different tile_sizes
        moe = CuteDslMoEWrapper(
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            use_cuda_graph=False,
        )

        # Get the filtered list of valid tactics for this problem size
        inputs = [
            tensors["x"],
            tensors["x_sf"],
            tensors["token_selected_experts"],
            tensors["token_final_scales"],
            tensors["w1_weight"],
            tensors["w1_weight_sf"],
            tensors["w1_alpha"],
            tensors["fc2_input_scale"],
            tensors["w2_weight"],
            tensors["w2_weight_sf"],
            tensors["w2_alpha"],
        ]
        valid_tactics = moe._runner.get_valid_tactics(inputs, None)
        assert len(valid_tactics) > 0, "No valid tactics found"

        num_passed = 0
        num_failed = 0
        for tactic in valid_tactics:
            tile_size = tactic[0]
            result = moe.run(
                x=tensors["x"],
                x_sf=tensors["x_sf"],
                token_selected_experts=tensors["token_selected_experts"],
                token_final_scales=tensors["token_final_scales"],
                w1_weight=tensors["w1_weight"],
                w1_weight_sf=tensors["w1_weight_sf"],
                w1_alpha=tensors["w1_alpha"],
                fc2_input_scale=tensors["fc2_input_scale"],
                w2_weight=tensors["w2_weight"],
                w2_weight_sf=tensors["w2_weight_sf"],
                w2_alpha=tensors["w2_alpha"],
                tactic=tactic,
            )

            assert result.shape == (num_tokens, hidden_size)
            assert not torch.isnan(result).any(), f"NaN in output for tactic {tactic}"
            assert not torch.isinf(result).any(), f"Inf in output for tactic {tactic}"

            passed, percent_within, atol = check_accuracy(result, ref_output)
            if passed:
                num_passed += 1
            else:
                num_failed += 1
                # Don't fail immediately; report all failures at the end
                print(
                    f"[FAIL] tactic tile_size={tile_size} "
                    f"gemm1={tactic[1][0]},{tactic[1][1]} "
                    f"gemm2={tactic[2][0]},{tactic[2][1]}: "
                    f"{percent_within * 100:.2f}% within tolerance (atol={atol:.4f})"
                )

        total = len(valid_tactics)
        assert num_failed == 0, (
            f"{num_failed}/{total} tactics failed accuracy check "
            f"(tokens={num_tokens}, hidden={hidden_size}, "
            f"intermediate={intermediate_size}, experts={num_experts}, top_k={top_k})"
        )


# ============================================================================
# moe_output_memset_inplace (dense Path A) — unit tests
# ============================================================================
#
# Tests for the dense cudaMemsetAsync wrapper that mirrors TRT-LLM's
# `moe_output_memset_inplace` Path A. Used in `_moe_core_impl` before GEMM2
# finalize to zero the active output slice for the atomic scatter-add.
# See flashinfer/fused_moe/cute_dsl/moe_utils.py:moe_output_memset_inplace
# for the function and the audit doc follow-up #11 for the scope decision.


@cute_dsl_available
@sm10x_required
class TestMoeOutputMemsetInplace:
    """Correctness + stream-handling tests for the dense memset wrapper."""

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize(
        "shape",
        [
            (1, 7168),  # decode N=1, DSv3 hidden
            (64, 1024),  # generic small
        ],
    )
    def test_zeros_buffer(self, dtype, shape):
        """Buffer is fully zeroed regardless of starting contents."""
        x = torch.randn(*shape, device="cuda", dtype=dtype)
        assert not (x == 0).all(), (
            "test setup invariant: a random tensor must not be all-zeros"
        )

        from flashinfer.fused_moe.cute_dsl.moe_utils import (
            moe_output_memset_inplace,
        )

        moe_output_memset_inplace(x)
        torch.cuda.synchronize()

        assert (x == 0).all(), (
            f"moe_output_memset_inplace did not zero the buffer "
            f"(shape={shape}, dtype={dtype})"
        )

    def test_unsupported_dtype_raises(self):
        """Reject dtypes we don't bind before native dispatch."""
        from flashinfer.fused_moe.cute_dsl.moe_utils import (
            moe_output_memset_inplace,
        )

        x = torch.randn(16, 32, device="cuda", dtype=torch.float32)
        with pytest.raises(ValueError, match="only supports"):
            moe_output_memset_inplace(x)

    def test_cuda_graph_capture(self):
        """
        Verify the wrapper captures cleanly into a CUDA graph and replays.

        CUDA-graph capture requires every queued op to land on the capture
        stream. If the wrapper's memset ended up on a *different* stream
        (e.g. TVM FFI's env stream when the Python current stream is the
        capture stream), capture would either error or produce an
        inconsistent graph whose replay doesn't zero the buffer. A clean
        capture + correct replay is strong evidence that the explicit
        stream pointer is being honored by the C++ binding.
        """
        from flashinfer.fused_moe.cute_dsl.moe_utils import (
            moe_output_memset_inplace,
        )

        x = torch.randn(128, 2048, device="cuda", dtype=torch.bfloat16)

        # Warm up on the capture stream so JIT compile doesn't race capture.
        capture_stream = torch.cuda.Stream()
        capture_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(capture_stream):
            moe_output_memset_inplace(x)
        torch.cuda.current_stream().wait_stream(capture_stream)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        x.fill_(7.0)
        with torch.cuda.graph(graph, stream=capture_stream):
            moe_output_memset_inplace(x)

        # Replay: refill with non-zero so a successful replay is observable.
        x.fill_(7.0)
        torch.cuda.synchronize()
        graph.replay()
        torch.cuda.synchronize()
        assert (x == 0).all(), (
            "CUDA graph replay did not zero the buffer — wrapper's memset "
            "is not being captured onto the capture stream"
        )


class TestMoeOutputMemsetInplaceContract:
    """
    Python-level contract test for ``moe_output_memset_inplace``.

    Intentionally NOT decorated with ``@cute_dsl_available`` /
    ``@sm100_required`` — this test does not touch the GPU at all
    (CPU tensor, monkeypatched FFI dispatch, monkeypatched stream
    getter), so it runs everywhere and catches the highest-priority
    Python-side regressions deterministically.
    """

    @pytest.mark.parametrize("ptr", [0, 12345])
    def test_explicit_memset_stream_ptr(self, monkeypatch, ptr):
        from flashinfer.fused_moe.cute_dsl import moe_utils

        calls = []
        tensor = torch.empty((3, 16), dtype=torch.bfloat16)
        monkeypatch.setattr(
            moe_utils,
            "_get_moe_utils_module",
            lambda: {
                "flashinfer_moe_output_memset_inplace_bf16": lambda *a: calls.append(a)
            },
        )
        monkeypatch.setattr(
            moe_utils, "_get_cuda_stream_ptr", lambda: pytest.fail("unexpected lookup")
        )
        moe_utils._moe_output_memset_on_stream(tensor, ptr)
        assert calls == [(tensor.data_ptr(), 3, 16, ptr)]

    def test_passes_current_torch_stream_ptr_to_binding(self, monkeypatch):
        """
        Verify the wrapper passes the FFI binding:
          - the right ``data_ptr`` (positional 1)
          - ``num_tokens`` and ``hidden_size`` (positional 2/3)
          - the result of ``_get_cuda_stream_ptr()`` (positional 4)

        Catches Python-side regressions:
          - dropping the ``_get_cuda_stream_ptr()`` argument
          - passing 0 (which would fall back to TVM FFI's env stream)
          - changing the order of FFI arguments
          - calling the wrong dtype-suffixed entry point

        Monkeypatches both ``_get_moe_utils_module`` (to capture the
        FFI call) and ``_get_cuda_stream_ptr`` (to return a known
        sentinel), so the test is fully deterministic and CPU-only.
        """
        from flashinfer.fused_moe.cute_dsl import moe_utils

        captured = {}

        def fake_memset(ptr, num_tokens, hidden_size, stream_ptr):
            captured["ptr"] = ptr
            captured["num_tokens"] = num_tokens
            captured["hidden_size"] = hidden_size
            captured["stream_ptr"] = stream_ptr

        SENTINEL_STREAM_PTR = 0x123456789ABCDEF0
        monkeypatch.setattr(
            moe_utils,
            "_get_moe_utils_module",
            lambda: {"flashinfer_moe_output_memset_inplace_bf16": fake_memset},
        )
        monkeypatch.setattr(
            moe_utils, "_get_cuda_stream_ptr", lambda: SENTINEL_STREAM_PTR
        )

        x = torch.empty((2, 3), device="cpu", dtype=torch.bfloat16)
        moe_utils.moe_output_memset_inplace(x)

        assert captured["ptr"] == x.data_ptr(), (
            "wrapper passed wrong data_ptr to FFI binding"
        )
        assert captured["num_tokens"] == 2, "wrapper passed wrong num_tokens"
        assert captured["hidden_size"] == 3, "wrapper passed wrong hidden_size"
        assert captured["stream_ptr"] == SENTINEL_STREAM_PTR, (
            "wrapper did not pass `_get_cuda_stream_ptr()`'s return value "
            "as the 4th FFI argument — the active PyTorch stream would be "
            "lost on the C++ side. Likely cause: `_get_cuda_stream_ptr()` "
            "was dropped, replaced with 0, or the FFI argument order "
            "changed."
        )

    @pytest.mark.parametrize(
        ("tensor", "match"),
        [
            (torch.empty((2, 3), dtype=torch.float32), "only supports"),
            (torch.empty((2, 3, 4), dtype=torch.bfloat16), "2D tensor"),
            (torch.empty((2, 3), dtype=torch.bfloat16).t(), "contiguous"),
        ],
    )
    def test_rejects_invalid_inputs_before_native_dispatch(
        self, monkeypatch, tensor, match
    ):
        """Validate dangerous inputs before resolving the native binding."""
        from flashinfer.fused_moe.cute_dsl import moe_utils

        def fail_module_load():
            raise AssertionError("native binding should not be loaded")

        monkeypatch.setattr(moe_utils, "_get_moe_utils_module", fail_module_load)
        with pytest.raises(ValueError, match=match):
            moe_utils.moe_output_memset_inplace(tensor)


@cute_dsl_available
@mxfp8_required
@pytest.mark.parametrize(
    "tactic,hidden_size,swiglu_alpha,swiglu_beta,swiglu_limit,check_contract",
    [
        pytest.param(
            (128, ((128, 128), (1, 1), False), ((128, 128), (1, 1), False)),
            256,
            1.0,
            0.0,
            torch.finfo(torch.float32).max,
            True,
            id="n128-bias-off",
        ),
        pytest.param(
            (128, ((128, 128), (1, 1), False), ((128, 64), (1, 1), False)),
            128,
            1.25,
            0.5,
            10.0,
            False,
            id="n64-custom-bias",
        ),
        pytest.param(
            (256, ((256, 128), (2, 1), False), ((256, 192), (2, 1), False)),
            384,
            1.702,
            1.0,
            7.0,
            False,
            id="n192-2cta-oai",
        ),
        pytest.param(
            (256, ((256, 128), (2, 1), False), ((256, 128), (2, 1), False)),
            256,
            1.702,
            1.0,
            7.0,
            False,
            id="n128-2cta-oai",
        ),
        pytest.param(
            (128, ((128, 128), (1, 1), False), ((128, 192), (1, 1), False)),
            384,
            1.0,
            0.0,
            torch.finfo(torch.float32).max,
            False,
            id="n192-1cta",
        ),
        pytest.param(
            (256, ((256, 128), (2, 1), False), ((256, 64), (2, 1), False)),
            128,
            1.25,
            0.5,
            10.0,
            False,
            id="n64-2cta-custom-bias",
        ),
        pytest.param(
            (128, ((128, 128), (1, 1), False), ((128, 192), (1, 1), False)),
            256,
            1.702,
            1.0,
            7.0,
            False,
            id="n192-partial-oai",
        ),
    ],
)
def test_w4a8_fused_moe_tactics_and_apis(
    monkeypatch,
    tactic,
    hidden_size,
    swiglu_alpha,
    swiglu_beta,
    swiglu_limit,
    check_contract,
):
    from flashinfer import (
        CuteDslMoEWrapper,
        CuteDslMxfp8Mxfp4MoEWrapper,
        cute_dsl_fused_moe,
        cute_dsl_fused_moe_mxfp8_mxfp4,
        mxfp8_quantize,
    )
    from flashinfer.autotuner import AutoTuner
    from flashinfer.fused_moe import CuteDslConfig, QuantConfig, QuantFormat

    torch.manual_seed(20260827)
    device = torch.device("cuda")
    num_tokens, num_experts, top_k = 17, 2, 2
    intermediate_size = 128
    x_bf16 = (
        torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device=device) / 2
    )
    x, x_sf = mxfp8_quantize(x_bf16, is_sf_swizzled_layout=False, alignment=128)
    x_sf = x_sf.view(torch.uint8).reshape(num_tokens, hidden_size // 32)
    topk_ids = (
        torch.arange(num_experts, dtype=torch.int32, device=device)
        .expand(num_tokens, top_k)
        .contiguous()
    )
    topk_weights = torch.full(
        (num_tokens, top_k), 1 / top_k, dtype=torch.float32, device=device
    )
    w1 = (
        torch.randn(
            num_experts,
            2 * intermediate_size,
            hidden_size,
            dtype=torch.bfloat16,
            device=device,
        )
        / 4
    )
    w2 = (
        torch.randn(
            num_experts,
            hidden_size,
            intermediate_size,
            dtype=torch.bfloat16,
            device=device,
        )
        / 4
    )
    view = CuteDslConfig.prepare_weights(
        w1,
        w2,
        quant=QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.MXFP8),
        num_local_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        device=device,
    )
    inputs = dict(
        x=x,
        x_sf=x_sf,
        token_selected_experts=topk_ids,
        token_final_scales=topk_weights,
        w1_weight=view["w1_weight"],
        w1_weight_sf=view["w1_weight_sf"],
        w1_alpha=view["w1_alpha"],
        fc2_input_scale=None,
        w2_weight=view["w2_weight"],
        w2_weight_sf=view["w2_weight_sf"],
        w2_alpha=view["w2_alpha"],
    )
    monkeypatch.setattr(
        AutoTuner,
        "choose_one",
        lambda *args, **kwargs: pytest.fail("explicit tactic invoked the autotuner"),
    )
    functional = cute_dsl_fused_moe(
        **inputs,
        num_experts=num_experts,
        top_k=top_k,
        quant_mode="w4a8",
        tactic=tactic,
        swiglu_alpha=swiglu_alpha,
        swiglu_beta=swiglu_beta,
        swiglu_limit=swiglu_limit,
        enable_pdl=False,
    )
    deprecated_inputs = dict(inputs)
    deprecated_inputs.pop("fc2_input_scale")
    deprecated_api_kwargs = dict(
        num_experts=num_experts,
        top_k=top_k,
        tactic=tactic,
        swiglu_alpha=swiglu_alpha,
        swiglu_beta=swiglu_beta,
        swiglu_limit=swiglu_limit,
        enable_pdl=False,
    )
    with pytest.warns(DeprecationWarning, match="cute_dsl_fused_moe_mxfp8_mxfp4"):
        deprecated_functional = cute_dsl_fused_moe_mxfp8_mxfp4(
            **deprecated_inputs, **deprecated_api_kwargs
        )
    wrapper = CuteDslMoEWrapper(
        num_experts=num_experts,
        top_k=top_k,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        quant_mode="w4a8",
        swiglu_alpha=swiglu_alpha,
        swiglu_beta=swiglu_beta,
        swiglu_limit=swiglu_limit,
        enable_pdl=False,
    )
    wrapped = wrapper.run(**inputs, tactic=tactic)
    with pytest.warns(DeprecationWarning, match="CuteDslMxfp8Mxfp4MoEWrapper"):
        deprecated_wrapper = CuteDslMxfp8Mxfp4MoEWrapper(
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            swiglu_alpha=swiglu_alpha,
            swiglu_beta=swiglu_beta,
            swiglu_limit=swiglu_limit,
            enable_pdl=False,
        )
    deprecated_wrapped = deprecated_wrapper.run(**deprecated_inputs, tactic=tactic)
    torch.testing.assert_close(functional, wrapped, atol=0.5, rtol=0.05)
    torch.testing.assert_close(functional, deprecated_functional, atol=0.5, rtol=0.05)
    torch.testing.assert_close(functional, deprecated_wrapped, atol=0.5, rtol=0.05)
    if check_contract:
        import inspect

        functional_params = inspect.signature(cute_dsl_fused_moe_mxfp8_mxfp4).parameters
        wrapper_params = inspect.signature(CuteDslMxfp8Mxfp4MoEWrapper.run).parameters
        assert "fc2_input_scale" not in functional_params
        assert "fc2_input_scale" not in wrapper_params
        assert "tactic" in functional_params
        assert "tactic" in wrapper_params

        snapshot = deprecated_wrapped.clone()
        rerun = deprecated_wrapper.run(**deprecated_inputs, tactic=tactic)
        assert torch.equal(snapshot, deprecated_wrapped)
        torch.testing.assert_close(functional, rerun, atol=0.5, rtol=0.05)

        smaller_inputs = dict(deprecated_inputs)
        for name in ("x", "x_sf", "token_selected_experts", "token_final_scales"):
            smaller_inputs[name] = smaller_inputs[name][:9]
        smaller = deprecated_wrapper.run(**smaller_inputs, tactic=tactic)
        assert smaller.shape == (9, hidden_size)
        assert torch.isfinite(smaller).all()

        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            streamed = deprecated_wrapper.run(**deprecated_inputs, tactic=tactic)
        stream.synchronize()
        assert streamed.shape == functional.shape

        bad_inputs = dict(
            deprecated_inputs,
            token_final_scales=topk_weights.to(torch.bfloat16),
        )
        with (
            pytest.warns(DeprecationWarning),
            pytest.raises(TypeError, match="token_final_scales"),
        ):
            cute_dsl_fused_moe_mxfp8_mxfp4(**bad_inputs, **deprecated_api_kwargs)
        bad_inputs = dict(
            deprecated_inputs,
            w1_weight_sf=deprecated_inputs["w1_weight_sf"].contiguous(),
        )
        with (
            pytest.warns(DeprecationWarning),
            pytest.raises(ValueError, match="MMA scale strides"),
        ):
            cute_dsl_fused_moe_mxfp8_mxfp4(**bad_inputs, **deprecated_api_kwargs)
    reference = compute_reference_moe_fp4(
        hidden_states=x_bf16,
        gemm1_weights=w1,
        gemm2_weights=w2,
        token_selected_experts=topk_ids,
        token_final_scales=topk_weights,
        num_tokens=num_tokens,
        num_experts=num_experts,
        top_k=top_k,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        swiglu_alpha=swiglu_alpha,
        swiglu_beta=swiglu_beta,
        swiglu_limit=swiglu_limit,
    )
    passed, percent_within, atol = check_accuracy(functional, reference)
    assert passed, f"Only {percent_within * 100:.2f}% within tolerance ({atol=:.4f})"


@cute_dsl_available
@sm10x_required
class TestRubinMultiCtaTacticRejected:
    """A Rubin tactic whose cluster spans several routing tiles must be refused.

    ``moe_sort`` leaves tile-metadata entries past ``num_non_exiting_tiles``
    uninitialized. A cluster over several routing tiles (1-CTA MMA with
    ``cluster_shape_m > 1``) would require the tile count handed to the kernel
    to be rounded up to a multiple of ``cluster_shape_m`` so every cluster
    reaches its barrier uniformly, which widens the kernels' bounds check past
    what routing wrote. Neither the rounding nor the matching buffer
    initialization is implemented. A 2-CTA MMA (``mma_inst_shape[0] == 256``)
    with ``cluster_shape_m == 2`` covers exactly one routing tile and is
    accepted (``test_two_cta_rubin_tactic_is_not_rejected``).

    ``get_valid_tactics`` filters these out during autotuning, but that path
    is bypassed by an explicitly supplied or cache-restored tactic, so
    ``_moe_core_impl`` refuses them too. Both paths are covered here, and the
    rejection is asserted to happen *before* routing runs.
    """

    pytestmark = _requires_dsl_arch

    @staticmethod
    def _rubin_tactic_params(
        gemm1_cluster_m: int, gemm2_cluster_m: int, gemm2_rubin: bool = True
    ):
        """Synthetic Rubin tactic parameters, optionally multi-CTA.

        With ``gemm2_rubin=False`` GEMM2 gets no Rubin MMA shapes, so the
        backstop has no CTA group size to check its cluster against.
        """
        return dict(
            gemm1_mma_tiler=(128, 128, 256),
            gemm1_mma_inst_shape=(128, 128, 128),
            gemm1_cluster_shape_mn=(gemm1_cluster_m, 1),
            gemm2_mma_tiler=(128, 128, 256) if gemm2_rubin else None,
            gemm2_mma_inst_shape=(128, 128, 128) if gemm2_rubin else None,
            gemm2_cluster_shape_mn=(gemm2_cluster_m, 1),
        )

    @pytest.mark.parametrize(
        "gemm1_cluster_m,gemm2_cluster_m,gemm2_rubin",
        [(2, 1, True), (1, 2, True), (2, 2, True), (1, 2, False)],
    )
    def test_rejected_before_routing(
        self,
        monkeypatch,
        gemm1_cluster_m: int,
        gemm2_cluster_m: int,
        gemm2_rubin: bool,
    ):
        """Rejection must precede ``moe_sort`` and any GEMM launch."""
        import flashinfer.fused_moe.cute_dsl.fused_moe as fused_moe_mod
        from flashinfer.fused_moe.cute_dsl.fused_moe import _moe_core_impl

        routing_calls = []

        def _tripwire(*args, **kwargs):
            routing_calls.append(1)
            raise AssertionError(
                "moe_sort ran before the multi-CTA tactic was rejected"
            )

        monkeypatch.setattr(fused_moe_mod, "moe_sort", _tripwire)

        num_experts, top_k = 256, 8
        tensors = create_moe_tensors(
            num_tokens=64,
            hidden_size=256,
            intermediate_size=512,
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=top_k,
        )

        with pytest.raises(NotImplementedError, match="cluster_shape_m"):
            _moe_core_impl(
                x=tensors["x"],
                x_sf=tensors["x_sf"],
                token_selected_experts=tensors["token_selected_experts"],
                token_final_scales=tensors["token_final_scales"],
                w1_weight=tensors["w1_weight"],
                w1_weight_sf=tensors["w1_weight_sf"],
                w1_alpha=tensors["w1_alpha"],
                fc2_input_scale=tensors["fc2_input_scale"],
                w2_weight=tensors["w2_weight"],
                w2_weight_sf=tensors["w2_weight_sf"],
                w2_alpha=tensors["w2_alpha"],
                num_experts=num_experts,
                top_k=top_k,
                num_local_experts=num_experts,
                output_dtype=torch.bfloat16,
                **self._rubin_tactic_params(
                    gemm1_cluster_m, gemm2_cluster_m, gemm2_rubin
                ),
            )

        assert not routing_calls, "routing ran despite an unsupported tactic"

    def test_single_cta_rubin_tactic_is_not_rejected(self, monkeypatch):
        """Guard against the check rejecting every Rubin tactic.

        Without this, a predicate inverted to ``>= 1`` would still pass the
        rejection cases above while disabling Rubin entirely.
        """
        import flashinfer.fused_moe.cute_dsl.fused_moe as fused_moe_mod
        from flashinfer.fused_moe.cute_dsl.fused_moe import _moe_core_impl

        class _Reached(Exception):
            pass

        def _tripwire(*args, **kwargs):
            raise _Reached

        monkeypatch.setattr(fused_moe_mod, "moe_sort", _tripwire)

        num_experts, top_k = 256, 8
        tensors = create_moe_tensors(
            num_tokens=64,
            hidden_size=256,
            intermediate_size=512,
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=top_k,
        )

        # Reaching moe_sort means the tactic was accepted, which is the point.
        with pytest.raises(_Reached):
            _moe_core_impl(
                x=tensors["x"],
                x_sf=tensors["x_sf"],
                token_selected_experts=tensors["token_selected_experts"],
                token_final_scales=tensors["token_final_scales"],
                w1_weight=tensors["w1_weight"],
                w1_weight_sf=tensors["w1_weight_sf"],
                w1_alpha=tensors["w1_alpha"],
                fc2_input_scale=tensors["fc2_input_scale"],
                w2_weight=tensors["w2_weight"],
                w2_weight_sf=tensors["w2_weight_sf"],
                w2_alpha=tensors["w2_alpha"],
                num_experts=num_experts,
                top_k=top_k,
                num_local_experts=num_experts,
                output_dtype=torch.bfloat16,
                **self._rubin_tactic_params(1, 1),
            )

    def test_two_cta_rubin_tactic_is_not_rejected(self, monkeypatch):
        """A 2-CTA tile-256 tactic (cluster (2, 1)) covers one routing tile.

        Both CTAs of the cluster map to the same moe_sort tile, so no tile
        count rounding or metadata initialization is needed and the runtime
        backstop must let it through to routing.
        """
        import flashinfer.fused_moe.cute_dsl.fused_moe as fused_moe_mod
        from flashinfer.fused_moe.cute_dsl.fused_moe import _moe_core_impl

        class _Reached(Exception):
            pass

        def _tripwire(*args, **kwargs):
            raise _Reached

        monkeypatch.setattr(fused_moe_mod, "moe_sort", _tripwire)

        num_experts, top_k = 256, 8
        tensors = create_moe_tensors(
            num_tokens=64,
            hidden_size=256,
            intermediate_size=512,
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=top_k,
        )

        with pytest.raises(_Reached):
            _moe_core_impl(
                x=tensors["x"],
                x_sf=tensors["x_sf"],
                token_selected_experts=tensors["token_selected_experts"],
                token_final_scales=tensors["token_final_scales"],
                w1_weight=tensors["w1_weight"],
                w1_weight_sf=tensors["w1_weight_sf"],
                w1_alpha=tensors["w1_alpha"],
                fc2_input_scale=tensors["fc2_input_scale"],
                w2_weight=tensors["w2_weight"],
                w2_weight_sf=tensors["w2_weight_sf"],
                w2_alpha=tensors["w2_alpha"],
                num_experts=num_experts,
                top_k=top_k,
                num_local_experts=num_experts,
                output_dtype=torch.bfloat16,
                tile_size=256,
                gemm1_mma_tiler=(256, 256, 256),
                gemm1_mma_inst_shape=(256, 256, 128),
                gemm1_cluster_shape_mn=(2, 1),
                gemm2_mma_tiler=(256, 256, 256),
                gemm2_mma_inst_shape=(128, 256, 128),
                gemm2_cluster_shape_mn=(1, 1),
            )

    def test_autotuner_filters_multi_cta_tactics(self):
        """``_tactic_ok`` must drop synthetic multi-CTA Rubin tactics.

        Complements the runtime backstop above: this is the primary
        rejection, applied while the autotuner enumerates candidates.
        """
        from flashinfer.fused_moe.cute_dsl.tuner import (
            ALL_RUBIN_MOE_TACTICS,
            _is_rubin_tactic,
        )

        assert ALL_RUBIN_MOE_TACTICS
        base_tile, base_gemm1, base_gemm2 = ALL_RUBIN_MOE_TACTICS[0]
        mma_tiler, mma_inst_shape, _, raster = base_gemm1
        synthetic = (
            base_tile,
            (mma_tiler, mma_inst_shape, (2, 1), raster),
            base_gemm2,
        )
        assert _is_rubin_tactic(synthetic), "synthetic tactic is not Rubin-shaped"
        assert synthetic not in ALL_RUBIN_MOE_TACTICS, (
            "a multi-CTA tactic is present in the enumerated Rubin list"
        )


def _rubin_tactic_with(predicate):
    """Return the first enumerated Rubin MoE tactic matching ``predicate``."""
    from flashinfer.fused_moe.cute_dsl.tuner import ALL_RUBIN_MOE_TACTICS

    return next(t for t in ALL_RUBIN_MOE_TACTICS if predicate(t))


@cute_dsl_available
@pytest.mark.skipif(not is_sm107(), reason="Rubin (SM107) MoE tactics")
class TestRubinTwoCtaAndClusterNTacticsAccuracy:
    """2-CTA tile-256 and cluster_shape_n=2 Rubin plans match the reference.

    Runs one plan of each new kind at the Qwen3-VL-235B MoE shape (128
    experts, top-8, hidden 4096, intermediate 1536). Random routing leaves
    partial routing tiles; balanced routing fills every tile.
    """

    pytestmark = _requires_dsl_arch

    @pytest.mark.parametrize("routing", ["random", "balanced"])
    @pytest.mark.parametrize(
        "pick",
        [
            pytest.param(
                lambda t: t[1][2] == (2, 1) and t[2][2] == (2, 1),
                id="2cta-fc1-2cta-finalize",
            ),
            pytest.param(
                lambda t: t[0] == 256 and t[2][2] == (1, 2),
                id="tile256-finalize-cluster-n2",
            ),
            pytest.param(
                lambda t: t[0] == 128 and t[2][2] == (1, 2),
                id="tile128-finalize-cluster-n2",
            ),
        ],
    )
    def test_accuracy(self, pick, routing: str):
        """Run the picked plan end to end and compare to the FP4 reference."""
        from flashinfer import CuteDslMoEWrapper
        from flashinfer.cute_dsl.utils import is_rubin_cute_dsl_available

        if not is_rubin_cute_dsl_available():
            pytest.skip("Rubin requires CuTe DSL 4.8")

        num_tokens, hidden_size, intermediate_size = 1024, 4096, 1536
        num_experts, top_k = 128, 8
        tactic = _rubin_tactic_with(pick)

        torch.manual_seed(0)
        tensors = create_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=top_k,
        )
        if routing == "balanced":
            expert_ids = torch.arange(
                num_tokens * top_k, device="cuda", dtype=torch.int32
            )
            tensors["token_selected_experts"] = (
                (expert_ids % num_experts).view(num_tokens, top_k).contiguous()
            )

        ref_output = compute_reference_moe_fp4(
            hidden_states=tensors["x_bf16"].float().cuda(),
            gemm1_weights=tensors["w1_weight_bf16"].float().cuda(),
            gemm2_weights=tensors["w2_weight_bf16"].float().cuda(),
            gemm1_alpha=tensors["w1_alpha"],
            gemm2_alpha=tensors["w2_alpha"],
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_tokens=num_tokens,
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            fc2_input_scale=tensors["fc2_input_scale"],
        )

        moe = CuteDslMoEWrapper(
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            use_cuda_graph=False,
        )
        inputs = [
            tensors["x"],
            tensors["x_sf"],
            tensors["token_selected_experts"],
            tensors["token_final_scales"],
            tensors["w1_weight"],
            tensors["w1_weight_sf"],
            tensors["w1_alpha"],
            tensors["fc2_input_scale"],
            tensors["w2_weight"],
            tensors["w2_weight_sf"],
            tensors["w2_alpha"],
        ]
        assert tactic in moe._runner.get_valid_tactics(inputs, None), (
            f"{tactic} is not offered for the Qwen3-VL MoE shape"
        )

        result = moe.run(
            x=tensors["x"],
            x_sf=tensors["x_sf"],
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            w1_weight=tensors["w1_weight"],
            w1_weight_sf=tensors["w1_weight_sf"],
            w1_alpha=tensors["w1_alpha"],
            fc2_input_scale=tensors["fc2_input_scale"],
            w2_weight=tensors["w2_weight"],
            w2_weight_sf=tensors["w2_weight_sf"],
            w2_alpha=tensors["w2_alpha"],
            tactic=tactic,
        )

        assert result.shape == (num_tokens, hidden_size)
        assert torch.isfinite(result).all(), f"non-finite output for {tactic}"
        passed, percent_within, atol = check_accuracy(result, ref_output)
        assert passed, (
            f"{tactic}: only {percent_within * 100:.2f}% within tolerance "
            f"(atol={atol:.4f})"
        )


@cute_dsl_available
@sm10x_required
class TestOddTileCountBoundsContract:
    """Exercise the active-count bounds contract at an *odd* tile count.

    ``moe_sort`` leaves tile-metadata entries past ``num_non_exiting_tiles``
    uninitialized; both GEMMs must read strictly within that count. An odd
    count is the interesting case, because a multi-CTA rounding scheme would
    round it up and read exactly one entry the routing kernel never wrote.

    Routing is constructed so the tile count is deterministic and odd, and
    the count is asserted at runtime -- without that assertion a change in
    tiling could silently make this an even-count test that proves nothing.

    Between CUDA-graph replays the routing is changed in place, so tail
    entries written by the previous replay remain in the buffers. If any
    consumer ever read past the active count, those stale values would
    surface as divergence rather than being harmlessly ignored.
    """

    pytestmark = _requires_dsl_arch

    TILE_SIZE = 128
    POISON = 0x7FFFFFFE

    @staticmethod
    def _routing_for_tile_count(num_tokens, top_k, target_tiles, device="cuda"):
        """Route every token across the first ``target_tiles`` experts.

        Each token picks ``top_k`` distinct experts from a window of
        ``target_tiles``, so exactly that many experts are non-empty. Sized
        so no expert exceeds one tile, making the tile count exactly
        ``target_tiles``.
        """
        assert target_tiles >= top_k, "need at least top_k experts to fill"
        idx = torch.arange(num_tokens, device=device).unsqueeze(1)
        offs = torch.arange(top_k, device=device).unsqueeze(0)
        return ((idx + offs) % target_tiles).to(torch.int32)

    @staticmethod
    def _default_tactic_kwargs():
        """Arch-correct tactic parameters for a direct ``_moe_core_impl`` call.

        SM107 rejects the Blackwell defaults outright ("SM107 requires the
        Rubin tactic parameters mma_tiler and mma_inst_shape"), so the tactic
        has to come from the same place the runner gets it. Filtered by
        signature because ``_extract_tactic_params`` also returns keys
        ``_moe_core_impl`` does not take (``is_rubin``, ``*_raster_along_m``).
        """
        import inspect

        from flashinfer.fused_moe.cute_dsl.fused_moe import _moe_core_impl
        from flashinfer.fused_moe.cute_dsl.tuner import (
            _extract_tactic_params,
            _get_default_tactic,
        )

        allowed = set(inspect.signature(_moe_core_impl).parameters)
        params = _extract_tactic_params(_get_default_tactic())
        return {k: v for k, v in params.items() if k in allowed}

    def _run_eager(self, tensors, buffers, num_experts, top_k, tactic_kwargs):
        from flashinfer.fused_moe.cute_dsl.fused_moe import _moe_core_impl

        return _moe_core_impl(
            x=tensors["x"],
            x_sf=tensors["x_sf"],
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            w1_weight=tensors["w1_weight"],
            w1_weight_sf=tensors["w1_weight_sf"],
            w1_alpha=tensors["w1_alpha"],
            fc2_input_scale=tensors["fc2_input_scale"],
            w2_weight=tensors["w2_weight"],
            w2_weight_sf=tensors["w2_weight_sf"],
            w2_alpha=tensors["w2_alpha"],
            num_experts=num_experts,
            top_k=top_k,
            num_local_experts=num_experts,
            moe_sort_buffers=buffers,
            output_dtype=torch.bfloat16,
            **tactic_kwargs,
        )

    @pytest.mark.parametrize("target_tiles", [9, 11])
    def test_odd_tile_count_with_poisoned_buffers(self, target_tiles: int):
        """Eager run at an odd tile count with both tile maps poisoned."""
        from flashinfer.fused_moe.cute_dsl.moe_utils import allocate_moe_sort_buffers

        assert target_tiles % 2 == 1, "this test is about odd tile counts"

        num_tokens, top_k = 64, 8
        hidden_size, intermediate_size = 256, 512
        num_experts = 256

        tensors = create_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=top_k,
        )
        tensors["token_selected_experts"] = self._routing_for_tile_count(
            num_tokens, top_k, target_tiles
        )

        tactic_kwargs = self._default_tactic_kwargs()
        tile_size = tactic_kwargs.get("tile_size", self.TILE_SIZE)
        buffers = allocate_moe_sort_buffers(
            num_tokens=num_tokens,
            num_experts=num_experts,
            top_k=top_k,
            num_local_experts=num_experts,
            tile_tokens_dim=tile_size,
            device="cuda",
        )
        assert buffers, "allocate_moe_sort_buffers returned nothing to poison"
        for buf in buffers.values():
            buf.fill_(self.POISON)

        result = self._run_eager(tensors, buffers, num_experts, top_k, tactic_kwargs)
        torch.cuda.synchronize()

        # The whole point of the test: confirm routing really produced an odd
        # count. If tiling changes, fail loudly instead of silently passing.
        active = int(buffers["out_num_non_exiting_tiles"][0].item())
        assert active == target_tiles, (
            f"expected {target_tiles} active tiles, routing produced {active}; "
            f"this test no longer exercises the odd-count case"
        )

        assert not torch.isnan(result).any(), "NaN with poisoned buffers"
        assert not torch.isinf(result).any(), "Inf with poisoned buffers"

        # Entries past the active count must still hold poison -- proof that
        # nothing wrote them and, combined with a correct result, that nothing
        # read them either.
        tail = buffers["out_tile_idx_to_expert_idx"][active:]
        assert (tail == self.POISON).all(), (
            "routing wrote past num_non_exiting_tiles; the uninitialized-tail "
            "contract documented in moe_sort no longer holds"
        )

        ref_output = compute_reference_moe_fp4(
            hidden_states=tensors["x_bf16"].float().cuda(),
            gemm1_weights=tensors["w1_weight_bf16"].float().cuda(),
            gemm2_weights=tensors["w2_weight_bf16"].float().cuda(),
            gemm1_alpha=tensors["w1_alpha"],
            gemm2_alpha=tensors["w2_alpha"],
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_tokens=num_tokens,
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            fc2_input_scale=tensors["fc2_input_scale"],
            num_local_experts=num_experts,
            local_expert_offset=0,
        )
        passed, percent_within, atol = check_accuracy(result, ref_output)
        assert passed, (
            f"odd tile count {target_tiles}: only {percent_within * 100:.2f}% "
            f"within tolerance (atol={atol:.4f}) -- a poison sentinel from "
            f"past the active count leaked into the result"
        )

    def test_cuda_graph_replay_with_changed_routing(self):
        """Replay at a shrinking odd tile count so a stale tail is present.

        Order matters: replaying 11 active tiles and then 9 leaves entries
        9-10 holding what the previous replay wrote. Replaying 9 then 11
        would grow the active prefix and overwrite those entries, so the
        stale-tail condition would never arise and the test would pass
        without exercising anything.

        The realized count is asserted after each replay, and the stale
        entries are checked to have actually survived, so the setup cannot
        silently stop reproducing the condition.
        """
        from flashinfer.fused_moe.cute_dsl.moe_utils import allocate_moe_sort_buffers

        num_tokens, top_k = 64, 8
        hidden_size, intermediate_size = 256, 512
        num_experts = 256
        high, low = 11, 9

        tensors = create_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=top_k,
        )
        routing_slot = tensors["token_selected_experts"]
        routing_high = self._routing_for_tile_count(num_tokens, top_k, high)
        routing_low = self._routing_for_tile_count(num_tokens, top_k, low)

        tactic_kwargs = self._default_tactic_kwargs()
        tile_size = tactic_kwargs.get("tile_size", self.TILE_SIZE)
        # Pre-allocated buffers are required for CUDA graph capture, and they
        # are also what makes the active count and the tail observable here.
        buffers = allocate_moe_sort_buffers(
            num_tokens=num_tokens,
            num_experts=num_experts,
            top_k=top_k,
            num_local_experts=num_experts,
            tile_tokens_dim=tile_size,
            device="cuda",
        )
        for buf in buffers.values():
            buf.fill_(self.POISON)

        def _run():
            return self._run_eager(tensors, buffers, num_experts, top_k, tactic_kwargs)

        routing_slot.copy_(routing_high)
        for _ in range(3):
            _run()
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            output = _run()
        torch.cuda.synchronize()

        expert_map = buffers["out_tile_idx_to_expert_idx"]
        stale_from_high = None

        for routing, expected, label in (
            (routing_high, high, "high"),
            (routing_low, low, "low"),
        ):
            # In place, so the captured graph reads the new routing and the
            # previous replay's tail values stay where they are.
            routing_slot.copy_(routing)
            g.replay()
            torch.cuda.synchronize()

            active = int(buffers["out_num_non_exiting_tiles"][0].item())
            assert active == expected, (
                f"replay {label}: expected {expected} active tiles, got "
                f"{active}; this test no longer exercises the intended counts"
            )

            if label == "high":
                stale_from_high = expert_map[low:high].clone()
            else:
                # The shrunk prefix must have left the previous replay's
                # entries untouched -- that is the stale tail whose being
                # ignored is the property under test.
                assert torch.equal(expert_map[low:high], stale_from_high), (
                    "entries beyond the active count were rewritten, so no "
                    "stale tail survived and this test proves nothing"
                )

            assert not torch.isnan(output).any(), f"NaN after replay {label}"
            assert not torch.isinf(output).any(), f"Inf after replay {label}"

            ref_output = compute_reference_moe_fp4(
                hidden_states=tensors["x_bf16"].float().cuda(),
                gemm1_weights=tensors["w1_weight_bf16"].float().cuda(),
                gemm2_weights=tensors["w2_weight_bf16"].float().cuda(),
                gemm1_alpha=tensors["w1_alpha"],
                gemm2_alpha=tensors["w2_alpha"],
                token_selected_experts=routing_slot,
                token_final_scales=tensors["token_final_scales"],
                num_tokens=num_tokens,
                num_experts=num_experts,
                top_k=top_k,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                fc2_input_scale=tensors["fc2_input_scale"],
                num_local_experts=num_experts,
                local_expert_offset=0,
            )
            passed, percent_within, atol = check_accuracy(output, ref_output)
            assert passed, (
                f"replay {label} ({expected} active tiles): only "
                f"{percent_within * 100:.2f}% within tolerance "
                f"(atol={atol:.4f}) -- a stale tile-map entry from the "
                f"previous replay leaked into this one"
            )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


@cute_dsl_available
@pytest.mark.parametrize("failed_domain", [0, 1])
@pytest.mark.parametrize("failed_gemm", ["fc1", "fc2"])
@pytest.mark.parametrize("use_memset_stream", [False, True])
def test_localized_streams_are_joined_on_failure(
    monkeypatch, failed_domain, failed_gemm, use_memset_stream
):
    """Join domain and optional memset streams before propagating a GEMM error."""
    from contextlib import nullcontext
    from unittest.mock import Mock, call

    from flashinfer.fused_moe.cute_dsl import fused_moe as module

    main_stream, memset_stream, done = Mock(), Mock(), Mock()
    packed = torch.empty((1, 128, 64), dtype=torch.uint8)
    scale = torch.ones(1)
    indices = torch.zeros(128, dtype=torch.int32)
    shard = dict(
        w1_weight=packed, w1_weight_sf=scale, w2_weight=packed, w2_weight_sf=scale
    )
    error = ValueError(f"{failed_gemm} failed")
    streams = [object(), object()]
    visited = []

    def launch(gemm, **kwargs):
        """Record each launch and fail at the selected GEMM and domain."""
        visited.append((gemm, kwargs["domain_id"]))
        if gemm == failed_gemm and kwargs["domain_id"] == failed_domain:
            raise error

    def execute(streams, fn, *inputs):
        """Validate domain inputs and emulate an executor that raises before joining."""
        assert list(inputs[0]) == list(range(len(streams)))
        return [fn(*args) for args in zip(*inputs, strict=True)]

    memset = Mock()
    finalize = Mock(side_effect=lambda **kw: launch("fc2", **kw))
    monkeypatch.setattr(module, "moe_sort", lambda **kw: (indices,) * 6)
    monkeypatch.setattr(module, "moe_output_memset_inplace", memset)
    monkeypatch.setattr(
        module,
        "blockscaled_contiguous_gather_grouped_gemm_act_fusion",
        lambda **kw: launch("fc1", **kw),
    )
    monkeypatch.setattr(
        module, "blockscaled_contiguous_grouped_gemm_finalize_fusion", finalize
    )
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: main_stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "Event", lambda: done)
    monkeypatch.setattr(torch.cuda, "execute_on_streams", execute, raising=False)
    with pytest.raises(ValueError) as exc:
        module._moe_core_impl(
            x=torch.empty((1, 64), dtype=torch.uint8),
            x_sf=scale,
            token_selected_experts=indices[:1, None],
            token_final_scales=scale,
            w1_weight=packed,
            w1_weight_sf=scale,
            w1_alpha=scale,
            fc2_input_scale=scale,
            w2_weight=packed,
            w2_weight_sf=scale,
            w2_alpha=scale,
            num_experts=1,
            top_k=1,
            num_local_experts=1,
            use_async_memset=False,
            gemm1_mma_tiler=(128, 128, 128),
            gemm1_mma_inst_shape=(128, 128, 64),
            sm_count=8,
            localized_weights=[shard, shard],
            localized_streams=streams,
            localized_memset_stream=memset_stream if use_memset_stream else None,
        )
    assert exc.value is error
    expected = [("fc1", 0), ("fc1", 1)] if failed_gemm == "fc2" else []
    expected += [(failed_gemm, i) for i in range(failed_domain + 1)]
    assert visited == expected
    assert main_stream.wait_stream.call_args_list == [call(s) for s in streams]
    if use_memset_stream:
        memset.assert_called_once()
        memset_stream.wait_stream.assert_called_once_with(main_stream)
        done.record.assert_called_once_with(memset_stream)
        main_stream.wait_event.assert_called_once_with(done)
    else:
        main_stream.wait_event.assert_not_called()
    if failed_gemm == "fc1":
        finalize.assert_not_called()


def _quantize_nvfp4_weight(w_bf16: torch.Tensor):
    """Pack expert weights as NVFP4 and convert scales to the MoE MMA layout."""
    from flashinfer.cute_dsl.utils import convert_sf_to_mma_layout
    from flashinfer.fp4_quantization import fp4_quantize

    e, n, k = w_bf16.shape
    q, sf = fp4_quantize(
        w_bf16.reshape(e * n, k).contiguous(),
        global_scale=torch.ones(1, dtype=torch.float32, device=w_bf16.device),
        sf_vec_size=16,
        is_sf_swizzled_layout=True,
    )
    return q.view(e, n, k // 2), convert_sf_to_mma_layout(
        sf, m=n, k=k, num_groups=e, sf_vec_size=16
    )


@cute_dsl_available
@pytest.mark.skipif(not is_sm107(), reason="localized MoE is Rubin (SM107) only")
@pytest.mark.parametrize(
    "num_tokens,hidden_size,intermediate_size,num_experts,top_k",
    [(128, 256, 512, 8, 1), (515, 1024, 2048, 32, 8)],
)
@pytest.mark.parametrize("output_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("use_memset_stream", [False, True])
@pytest.mark.parametrize("stream_kind", ["ordinary", "green_context"])
def test_localized_moe_matches_full_width(
    monkeypatch,
    stream_kind,
    num_tokens,
    hidden_size,
    intermediate_size,
    num_experts,
    top_k,
    output_dtype,
    use_memset_stream,
):
    """Run the real localized kernels against the full-width path.

    Each domain computes its columns with the full reduction, so top_k=1 must
    match bitwise; larger top_k differs only by atomic-add order. The
    full-width weights handed to the localized call have released storage,
    so neither eager execution, autotuning, nor graph replay may read them.
    """
    from flashinfer import autotune, cute_dsl_fused_moe
    from flashinfer.cute_dsl import is_rubin_cute_dsl_available

    from .utils import interleave_linear_and_gate

    if not is_rubin_cute_dsl_available():
        pytest.skip("Rubin requires CuTe DSL 4.8")
    # Localized calls use the real PyTorch executor, streams, and kernels.
    half_sms = torch.cuda.get_device_properties(0).multi_processor_count // 2
    if stream_kind == "green_context":
        green_contexts = pytest.importorskip("torch.cuda.green_contexts")
        if not hasattr(green_contexts, "GreenContext"):
            pytest.skip("PyTorch build has no GreenContext")
        contexts = [
            green_contexts.GreenContext.create(num_sms=half_sms, device_id=0)
            for _ in range(2)
        ]
        domain_streams = [context.Stream() for context in contexts]
    else:
        domain_streams = [torch.cuda.Stream(), torch.cuda.Stream()]

    t = create_moe_tensors(
        num_tokens=num_tokens,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_experts=num_experts,
        num_local_experts=num_experts,
        top_k=top_k,
    )
    # Domain d owns FC1 rows [d*I, (d+1)*I) of the interleaved gate/up layout
    # and FC2 rows [d*H/2, (d+1)*H/2).
    w1_interleaved = interleave_linear_and_gate(t["w1_weight_bf16"], 64, dim=1)
    half_h = hidden_size // 2
    shards = []
    for d in range(2):
        w1, w1_sf = _quantize_nvfp4_weight(
            w1_interleaved[:, d * intermediate_size : (d + 1) * intermediate_size]
        )
        w2, w2_sf = _quantize_nvfp4_weight(
            t["w2_weight_bf16"][:, d * half_h : (d + 1) * half_h]
        )
        shards.append(
            {
                "w1_weight": w1,
                "w1_weight_sf": w1_sf,
                "w2_weight": w2,
                "w2_weight_sf": w2_sf,
            }
        )

    common = dict(
        x=t["x"],
        x_sf=t["x_sf"],
        token_selected_experts=t["token_selected_experts"],
        token_final_scales=t["token_final_scales"],
        w1_alpha=t["w1_alpha"],
        fc2_input_scale=t["fc2_input_scale"],
        w2_alpha=t["w2_alpha"],
        num_experts=num_experts,
        top_k=top_k,
        output_dtype=output_dtype,
    )
    # Ordinary execution must remain usable without the new PyTorch API.
    with monkeypatch.context() as patch:
        patch.delattr(torch.cuda, "execute_on_streams", raising=False)
        full = cute_dsl_fused_moe(
            w1_weight=t["w1_weight"],
            w1_weight_sf=t["w1_weight_sf"],
            w2_weight=t["w2_weight"],
            w2_weight_sf=t["w2_weight_sf"],
            **common,
        )
    assert full.shape == (num_tokens, hidden_size)
    assert full.dtype == output_dtype

    if not hasattr(torch.cuda, "execute_on_streams"):
        pytest.skip("Localized execution requires torch.cuda.execute_on_streams")

    placeholders = {}
    for name in ("w1_weight", "w1_weight_sf", "w2_weight", "w2_weight_sf"):
        placeholder = t[name].clone()
        placeholder.untyped_storage().resize_(0)
        placeholders[name] = placeholder
    localized_kwargs = dict(
        localized_weights=shards,
        localized_streams=domain_streams,
        localized_sm_count=half_sms,
        localized_memset_stream=torch.cuda.Stream() if use_memset_stream else None,
    )
    # Default tactic first: same per-column math as the full-width control.
    localized = cute_dsl_fused_moe(**placeholders, **localized_kwargs, **common)
    if hidden_size == 256:
        # A 256-column FC2 tile must not write past a 128-column shard.
        partial_n_tactic = (
            128,
            ((128, 128, 256), (128, 128, 128), (1, 1), False),
            ((128, 256, 256), (128, 256, 128), (1, 1), False),
        )
        partial_n = cute_dsl_fused_moe(
            **placeholders, **localized_kwargs, **common, tactic=partial_n_tactic
        )
        torch.cuda.synchronize()
        torch.testing.assert_close(
            partial_n.float(), full.float(), atol=2e-2, rtol=2e-2
        )
    with autotune(True):
        cute_dsl_fused_moe(**placeholders, **localized_kwargs, **common)
    tuned = cute_dsl_fused_moe(**placeholders, **localized_kwargs, **common)
    torch.cuda.synchronize()

    assert localized.shape == full.shape
    assert localized.dtype == tuned.dtype == output_dtype
    assert localized.abs().max() > 0
    if top_k == 1:
        torch.testing.assert_close(localized, full, atol=0, rtol=0)
    else:
        torch.testing.assert_close(
            localized.float(), full.float(), atol=2e-2, rtol=2e-2
        )
    torch.testing.assert_close(tuned.float(), full.float(), atol=2e-2, rtol=2e-2)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = cute_dsl_fused_moe(**placeholders, **localized_kwargs, **common)
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    assert captured.shape == full.shape
    assert captured.dtype == output_dtype
    torch.testing.assert_close(captured.float(), full.float(), atol=2e-2, rtol=2e-2)


def test_cute_dsl_pinned_4over6_requires_w4a4_per_token():
    """A pinned recipe off the W4A4 per-token path is refused before device work."""
    from flashinfer import cute_dsl_fused_moe

    e, h, i, k, t = 4, 256, 512, 2, 8
    kwargs = dict(
        x=torch.empty(t, h // 2, dtype=torch.uint8),
        x_sf=torch.empty(t, h // 16, dtype=torch.uint8),
        token_selected_experts=torch.zeros(t, k, dtype=torch.int32),
        token_final_scales=torch.ones(t, k, dtype=torch.float32),
        w1_weight=torch.empty(e, 2 * i, h // 2, dtype=torch.uint8),
        w1_weight_sf=torch.empty(e, 2 * i, h // 16, dtype=torch.uint8),
        w1_alpha=torch.ones(e, dtype=torch.float32),
        fc2_input_scale=torch.ones(1, dtype=torch.float32),
        w2_weight=torch.empty(e, h, i // 2, dtype=torch.uint8),
        w2_weight_sf=torch.empty(e, h, i // 16, dtype=torch.uint8),
        w2_alpha=torch.ones(e, dtype=torch.float32),
        num_experts=e,
        top_k=k,
    )
    with pytest.raises(ValueError, match="per_token_scale"):
        cute_dsl_fused_moe(**kwargs, nvfp4_4over6=NVFP44Over6Config())
    with pytest.raises(ValueError, match="w4a4"):
        cute_dsl_fused_moe(
            **kwargs,
            quant_mode="w4a8",
            per_token_scale=torch.ones(t, dtype=torch.float32),
            nvfp4_4over6=NVFP44Over6Config(),
        )


@sm100_required
@cute_dsl_available
@pytest.mark.parametrize(
    "swap_ab,use_fused_finalize,disable_fp4_quant_fast_math",
    [
        pytest.param(False, True, False, id="legacy-fused"),
        pytest.param(True, False, False, id="swap-ab-fast"),
        pytest.param(True, False, True, id="swap-ab-strict"),
    ],
)
@pytest.mark.parametrize(
    "recipe",
    [
        pytest.param(NVFP44Over6Config(), id="e4m3_max448"),
        pytest.param(NVFP44Over6Config(e4m3_max=256), id="e4m3_max256"),
    ],
)
def test_cute_dsl_pinned_recipe_matches_env(
    recipe, swap_ab, use_fused_finalize, disable_fp4_quant_fast_math, monkeypatch
):
    """``nvfp4_4over6=`` selects, bit for bit, the per-token GEMM2-input
    quantizer the environment selects, through both public entry points."""
    from flashinfer import CuteDslMoEWrapper, cute_dsl_fused_moe
    from flashinfer.quantization.nvfp4_quantization_utils import (
        nvfp4_per_token_scale_inv,
    )
    from .utils import env_var, nvfp4_4over6_env

    monkeypatch.setenv(
        "FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH",
        "1" if disable_fp4_quant_fast_math else "0",
    )
    monkeypatch.setenv("FLASHINFER_NVFP4_4OVER6_ERR_MODE", recipe.err_mode_name)
    monkeypatch.setenv(
        "FLASHINFER_NVFP4_4OVER6_ERR_USE_FAST_MATH",
        "1" if recipe.err_use_fast_math else "0",
    )
    num_tokens, hidden_size, intermediate_size = 64, 256, 512
    num_experts, top_k = 8, 2
    e4m3_use_256 = "1" if recipe.e4m3_max == 256 else "0"
    with (
        env_var("FLASHINFER_NVFP4_4OVER6_E4M3_USE_256", e4m3_use_256),
        nvfp4_4over6_env(True),
    ):
        tensors = create_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=top_k,
            gated=True,
            use_per_token_activation=True,
            swap_ab=swap_ab,
        )
    # The GEMM2-input scale is pinned to the recipe for every leg; the kernel
    # ranks 4over6 candidates against it, so the legs must share it.
    fc2_input_scale = torch.tensor(
        [nvfp4_per_token_scale_inv(recipe)], device="cuda", dtype=torch.float32
    )
    common = dict(
        x=tensors["x"],
        x_sf=tensors["x_sf"],
        token_selected_experts=tensors["token_selected_experts"],
        token_final_scales=tensors["token_final_scales"],
        w1_weight=tensors["w1_weight"],
        w1_weight_sf=tensors["w1_weight_sf"],
        w1_alpha=tensors["w1_alpha"],
        fc2_input_scale=fc2_input_scale,
        w2_weight=tensors["w2_weight"],
        w2_weight_sf=tensors["w2_weight_sf"],
        w2_alpha=tensors["w2_alpha"],
        per_token_scale=tensors["x_per_token_scale"],
    )
    wrapper = CuteDslMoEWrapper(
        num_experts=num_experts,
        top_k=top_k,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        quant_mode="w4a4",
        swap_ab=swap_ab,
        use_fused_finalize=use_fused_finalize,
    )

    def run(**extra):
        functional = cute_dsl_fused_moe(
            **common,
            num_experts=num_experts,
            top_k=top_k,
            swap_ab=swap_ab,
            use_fused_finalize=use_fused_finalize,
            **extra,
        )
        wrapped = wrapper.run(**common, **extra)
        torch.cuda.synchronize()
        if swap_ab:
            effective_recipe = (
                resolve_nvfp4_4over6(extra["nvfp4_4over6"])
                if "nvfp4_4over6" in extra
                else resolve_nvfp4_4over6()
            )
            expected = swap_ab_reference.cute_dsl_moe_reference(
                **common,
                swap_ab=True,
                nvfp4_4over6_config=effective_recipe,
                disable_fp4_quant_fast_math=disable_fp4_quant_fast_math,
            )
            assert_cute_dsl_moe_bits(functional, expected)
            assert_cute_dsl_moe_bits(wrapped, expected)
        return functional.clone(), wrapped.clone()

    with (
        env_var("FLASHINFER_NVFP4_4OVER6_E4M3_USE_256", e4m3_use_256),
        nvfp4_4over6_env(True),
    ):
        env_on = run()
        none_under_env_on = run(nvfp4_4over6=None)
    with nvfp4_4over6_env(False):
        env_off = run()
        pinned_under_env_off = run(nvfp4_4over6=recipe)

    for leg in range(2):  # functional, wrapper
        # The recipe must change the output, or the equalities are vacuous.
        assert not torch.equal(env_on[leg], env_off[leg])
        assert torch.equal(pinned_under_env_off[leg], env_on[leg])
        assert torch.equal(none_under_env_on[leg], env_off[leg])


def _make_swiglu_parameter_sensitivity_case(scale=1.0):
    # Exact representable NVFP4 operands isolate parameter plumbing from weight
    # quantization noise. x=6, gate weight=6, up weight=12; expert scale gives
    # gate 0.5 or 1.0, where sigmoid alpha changes the result substantially.
    from flashinfer.fp4_quantization import fp4_quantize
    from flashinfer.cute_dsl.utils import convert_sf_to_mma_layout
    from flashinfer.fused_moe.prepare import _cute_dsl_gated_weight_group_size
    from tests.moe.utils import interleave_linear_and_gate, _fp4_quantize_per_expert

    experts, hidden, intermediate, tokens = 256, 256, 512, 128
    x = torch.zeros((tokens, hidden), device="cuda", dtype=torch.bfloat16)
    x[:, 0] = 6.0
    w1 = torch.zeros(
        (experts, 2 * intermediate, hidden), device="cuda", dtype=torch.bfloat16
    )
    w1[:, :intermediate, 0] = 12.0
    w1[:, intermediate:, 0] = 6.0
    w2 = torch.zeros(
        (experts, hidden, intermediate), device="cuda", dtype=torch.bfloat16
    )
    w2[:, 0, 0] = 6.0
    one = torch.ones(1, device="cuda")
    xq, xsf = fp4_quantize(
        x, global_scale=one, sf_vec_size=16, is_sf_swizzled_layout=False
    )
    interleaved = interleave_linear_and_gate(
        w1,
        group_size=_cute_dsl_gated_weight_group_size(w1.device, swap_ab=False),
        dim=1,
    )
    w1q, sf1 = _fp4_quantize_per_expert(interleaved, one, 16)
    sf1 = convert_sf_to_mma_layout(
        sf1, m=2 * intermediate, k=hidden, num_groups=experts, sf_vec_size=16
    )
    w2q, sf2 = fp4_quantize(
        w2.view(experts * hidden, intermediate),
        global_scale=one,
        sf_vec_size=16,
        is_sf_swizzled_layout=True,
    )
    sf2 = convert_sf_to_mma_layout(
        sf2, m=hidden, k=intermediate, num_groups=experts, sf_vec_size=16
    )
    tensors = dict(
        x=xq,
        x_sf=xsf.unsqueeze(-1),
        x_bf16=x,
        x_ref=x.float(),
        x_per_token_scale=None,
        token_selected_experts=torch.tensor([0, 1], device="cuda", dtype=torch.int32)
        .expand(tokens, 2)
        .contiguous(),
        token_final_scales=torch.full((tokens, 2), 0.5, device="cuda"),
        w1_weight=w1q,
        w1_weight_sf=sf1,
        w1_weight_bf16=w1,
        w1_alpha=torch.full((experts,), float(scale) / 72.0, device="cuda"),
        w2_weight=w2q.view(experts, hidden, intermediate // 2),
        w2_weight_sf=sf2,
        w2_weight_bf16=w2,
        w2_alpha=torch.ones(experts, device="cuda"),
        fc2_input_scale=one,
    )
    api, ref = _prepare_moe_quant_mode_inputs(tensors, "w4a4")
    common = dict(
        token_selected_experts=tensors["token_selected_experts"],
        token_final_scales=tensors["token_final_scales"],
        num_experts=experts,
        top_k=2,
        activation_type=ActivationType.Swiglu,
    )
    inputs = dict(
        common,
        **api,
        **{
            k: tensors[k]
            for k in [
                "w1_weight",
                "w1_weight_sf",
                "w1_alpha",
                "w2_weight",
                "w2_weight_sf",
                "w2_alpha",
            ]
        },
        quant_mode="w4a4",
        use_fused_finalize=True,
    )
    reference = dict(
        common,
        **ref,
        num_tokens=tokens,
        hidden_size=hidden,
        intermediate_size=intermediate,
    )
    return tensors, inputs, reference


@cute_dsl_available
@sm10x_required
@_requires_dsl_arch
@pytest.mark.parametrize("scale", [1.0, 2.0])
@pytest.mark.parametrize(
    "alpha,beta,limit,omit",
    [
        (1.702, 0.0, 7.0, "alpha"),
        (1.0, 1.0, 0.1, "beta"),
        (1.702, 1.0, 7.0, "alpha"),
        (1.702, 1.0, 7.0, "beta"),
    ],
)
def test_swiglu_parameter_sensitivity(scale, alpha, beta, limit, omit):
    from flashinfer import cute_dsl_fused_moe

    tensors, inputs, ref_kwargs = _make_swiglu_parameter_sensitivity_case(scale)
    correct = dict(swiglu_alpha=alpha, swiglu_beta=beta, swiglu_limit=limit)
    wrong = dict(correct)
    wrong["swiglu_" + omit] = 1.0 if omit == "alpha" else 0.0
    expected = _compute_moe_quant_mode_reference(
        tensors, "w4a4", **ref_kwargs, **correct
    )
    good = cute_dsl_fused_moe(**inputs, **correct).float()
    bad = cute_dsl_fused_moe(**inputs, **wrong).float()
    torch.cuda.synchronize()
    assert expected.float().norm().item() > 0, (
        "Negative-control reference must have nonzero signal"
    )
    denom = expected.float().norm()
    good_error = ((good - expected.float()).norm() / denom).item()
    bad_error = ((bad - expected.float()).norm() / denom).item()
    assert good_error < 0.5 * bad_error, (
        f"Correct NVFP4 error {good_error} must be less than half the "
        f"error {bad_error} when {omit} is omitted"
    )


def _place_in_domain(domains, domain: int, tensor: torch.Tensor) -> torch.Tensor:
    """Copy a (possibly strided) tensor into one locality domain's memory, same layout."""
    numel = tensor.untyped_storage().nbytes() // tensor.element_size()
    base = domains.empty(domain, (numel,), tensor.dtype)
    placed = base.as_strided(tensor.shape, tensor.stride(), tensor.storage_offset())
    placed.copy_(tensor)
    return placed


def _mxfp8_intermediate_split_problem(
    domains, num_tokens, hidden_size, intermediate_size, num_experts, top_k
):
    """Full-width MXFP8 weights and the two intermediate-half shards, each in its domain."""
    from flashinfer import mxfp8_quantize
    from flashinfer.fused_moe import CuteDslConfig, QuantConfig, QuantFormat, ReLU2

    torch.manual_seed(0)
    device = torch.device("cuda")
    w1 = (
        torch.randn(
            num_experts,
            intermediate_size,
            hidden_size,
            device=device,
            dtype=torch.bfloat16,
        )
        / 4
    )
    w2 = (
        torch.randn(
            num_experts,
            hidden_size,
            intermediate_size,
            device=device,
            dtype=torch.bfloat16,
        )
        / 4
    )

    def prepare(fc1, fc2, inter):
        return CuteDslConfig.prepare_weights(
            fc1,
            fc2,
            quant=QuantConfig(QuantFormat.MXFP8, QuantFormat.MXFP8),
            activation=ReLU2(),
            swap_ab=False,
            num_local_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=inter,
        )

    full = prepare(w1, w2, intermediate_size)
    half = intermediate_size // 2
    shards = []
    for d in range(2):
        # MXFP8 scales cover 32 elements along K, so FC1 rows and FC2 K columns split at a
        # multiple of 128 quantize exactly as the matching part of the full-width weights.
        shard = prepare(
            w1[:, d * half : (d + 1) * half].contiguous(),
            w2[:, :, d * half : (d + 1) * half].contiguous(),
            half,
        )
        shards.append(
            {
                key: _place_in_domain(domains, d, shard[key])
                for key in ("w1_weight", "w1_weight_sf", "w2_weight", "w2_weight_sf")
            }
        )

    def routed_inputs(seed):
        torch.manual_seed(seed)
        x_bf16 = (
            torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device=device)
            / 2
        )
        x, x_sf = mxfp8_quantize(
            x_bf16, is_sf_swizzled_layout=False, alignment=128, backend="cuda"
        )
        experts = (
            torch.rand(num_tokens, num_experts, device=device)
            .topk(top_k, dim=1)
            .indices.to(torch.int32)
        )
        scales = torch.softmax(torch.randn(num_tokens, top_k, device=device), dim=1)
        return dict(
            x=x,
            x_sf=x_sf.view(torch.uint8).reshape(num_tokens, hidden_size // 32),
            token_selected_experts=experts.contiguous(),
            token_final_scales=scales.contiguous(),
        )

    return full, shards, routed_inputs, (w1, w2)


def _private_fc1_buffers(domains, num_tokens, top_k, num_experts, width):
    """Per-domain persistent FC1 output buffers sized for any routing tile size."""
    from flashinfer.fused_moe.cute_dsl.moe_utils import get_max_num_permuted_tokens
    from flashinfer.fused_moe.cute_dsl.tuner import VALID_TILE_SIZES

    rows = max(
        get_max_num_permuted_tokens(num_tokens, top_k, num_experts, tile)
        for tile in VALID_TILE_SIZES
    )
    rows = -(-rows // 128) * 128
    outs, scales = [], []
    for d in range(2):
        outs.append(domains.empty(d, (rows, width), torch.float8_e4m3fn))
        scale = domains.empty(d, (32, 4, rows // 128, 4, width // 128, 1), torch.uint8)
        scale.zero_()
        scales.append(scale)
    return {"gemm1_out": outs, "gemm1_out_scale": scales}


def _mxfp8_round_trip(t: torch.Tensor) -> torch.Tensor:
    """BF16 tensor rounded through MXFP8 (E4M3, one E8M0 scale per 32 along K)."""
    from flashinfer import mxfp8_quantize

    k = t.shape[-1]
    q, sf = mxfp8_quantize(
        t.reshape(-1, k).contiguous(), is_sf_swizzled_layout=False, backend="cuda"
    )
    scale = torch.exp2(sf.view(torch.uint8).reshape(-1, k // 32).float() - 127)
    return (q.float().reshape(-1, k // 32, 32) * scale[..., None]).reshape(t.shape)


def _mxfp8_relu2_moe_reference(inputs, w1, w2, alphas, activation):
    """FP32 non-gated MoE on the dequantized MXFP8 operands.

    ``activation`` maps the FC1 output; the kernel's MXFP8 requantization of the
    intermediate is not modeled.
    """
    num_tokens, hidden_size = inputs["x"].shape
    x_scale = torch.exp2(inputs["x_sf"].float() - 127)
    x = (
        inputs["x"].float().reshape(num_tokens, hidden_size // 32, 32)
        * x_scale[..., None]
    ).reshape(num_tokens, hidden_size)
    experts = inputs["token_selected_experts"]
    out = torch.zeros(num_tokens, hidden_size, dtype=torch.float32, device=x.device)
    for e in experts.unique().tolist():
        tokens, slots = (experts == e).nonzero(as_tuple=True)
        h = (x[tokens] @ w1[e].T) * alphas[0][e]
        y = (activation(h) @ w2[e].T) * alphas[1][e]
        out.index_add_(0, tokens, y * inputs["token_final_scales"][tokens, slots, None])
    return out


def _assert_close_to_full_width(localized, full, fc2_accumulator, top_k):
    """Both dies' K halves sum to the full-width FC2 up to rounding and atomic order."""
    assert localized.shape == full.shape and localized.dtype == full.dtype
    assert torch.isfinite(localized).all()
    diff = (localized.float() - full.float()).abs()
    scale = full.float().abs().amax().clamp_min(1e-6)
    # The full-width reference adds top_k BF16-rounded contributions per output with
    # atomics; "float32" rounds the localized sum once, "output" also rounds each
    # die's partial sum.
    if fc2_accumulator == "float32":
        bound = 2**-7 if top_k == 1 else 2**-6
    else:
        bound = 2**-5
    assert (diff.amax() / scale).item() <= bound, (diff.amax() / scale).item()
    assert (diff.mean() / scale).item() <= bound / 16, (diff.mean() / scale).item()


@cute_dsl_available
@pytest.mark.skipif(not is_sm107(), reason="locality domains are Rubin (SM107) only")
@pytest.mark.parametrize("activation", ["relu2", "clamped-relu2"])
@pytest.mark.parametrize("fc2_accumulator", ["float32", "output"])
@pytest.mark.parametrize("output_memset", ["overlap_fc1", "before_fork"])
@pytest.mark.parametrize(
    "num_tokens,hidden_size,intermediate_size,num_experts,top_k",
    [(128, 256, 512, 8, 1), (515, 1024, 2048, 32, 8)],
)
def test_localized_mxfp8_intermediate_split_matches_full_width(
    activation,
    fc2_accumulator,
    output_memset,
    num_tokens,
    hidden_size,
    intermediate_size,
    num_experts,
    top_k,
):
    """MXFP8 intermediate split + add (fc2_split="k") against the full-width kernel.

    Each locality domain holds half of every expert's FC1 rows and the matching FC2
    reduction columns in its own memory, and both add their partial sums into the
    output. The full-width weights handed to the localized call have released storage,
    so the localized path may not read them. With caller-provided FC1 buffers the call
    is captured in a CUDA graph and replayed on new inputs and routing.
    """
    from flashinfer import cute_dsl_fused_moe
    from flashinfer.locality_domain import (
        get_localized_domains,
        locality_domain_unsupported_reason,
    )

    if not hasattr(torch.cuda, "execute_on_streams"):
        pytest.skip("Localized execution requires torch.cuda.execute_on_streams")
    reason = locality_domain_unsupported_reason("cuda:0")
    if reason is not None:
        pytest.skip(f"CUDA locality domains are unavailable: {reason}")
    domains = get_localized_domains("cuda:0")
    full, shards, routed_inputs, (w1, w2) = _mxfp8_intermediate_split_problem(
        domains, num_tokens, hidden_size, intermediate_size, num_experts, top_k
    )
    if activation == "clamped-relu2":
        activation_kwargs = dict(
            activation_type=ActivationType.ClampedRelu2,
            clamped_relu2_limit=torch.tensor(
                [0.25], dtype=torch.float32, device="cuda"
            ),
        )
    else:
        activation_kwargs = dict(activation_type=ActivationType.Relu2)
    common = dict(
        w1_alpha=full["w1_alpha"],
        w2_alpha=full["w2_alpha"],
        fc2_input_scale=None,
        num_experts=num_experts,
        top_k=top_k,
        num_local_experts=num_experts,
        output_dtype=torch.bfloat16,
        quant_mode="mxfp8",
        **activation_kwargs,
    )
    full_weights = {
        key: full[key]
        for key in ("w1_weight", "w1_weight_sf", "w2_weight", "w2_weight_sf")
    }
    placeholders = {}
    for key, tensor in full_weights.items():
        placeholder = tensor.clone()
        placeholder.untyped_storage().resize_(0)
        placeholders[key] = placeholder
    options = {
        "fc2_split": "k",
        "fc2_accumulator": fc2_accumulator,
        "output_memset": output_memset,
    }
    localized_kwargs = dict(
        localized_weights=shards,
        localized_streams=list(domains.streams),
        localized_sm_count=int(domains.sm_counts[0]),
    )

    inputs = routed_inputs(1)
    reference = cute_dsl_fused_moe(**inputs, **full_weights, **common)
    localized = cute_dsl_fused_moe(
        **inputs,
        **placeholders,
        **common,
        **localized_kwargs,
        localized_options=options,
    )
    torch.cuda.synchronize()
    _assert_close_to_full_width(localized, reference, fc2_accumulator, top_k)

    # The full-width kernel shares the FC1 epilogue, so also check both outputs
    # against an independent FP32 reference: relu(h)^2, or relu(L * tanh(h / L))^2
    # for ClampedRelu2, which must be clearly closer than a hard clamp
    # min(relu(h), L)^2.
    limit = 0.25

    def relu2(h):
        return torch.relu(h).square()

    def tanh_clamp(h):
        return torch.relu(limit * torch.tanh(h / limit)).square()

    def hard_clamp(h):
        return torch.relu(h).clamp(max=limit).square()

    expected_act, other_act = (
        (tanh_clamp, hard_clamp)
        if activation == "clamped-relu2"
        else (relu2, tanh_clamp)
    )
    w1_ref, w2_ref = _mxfp8_round_trip(w1), _mxfp8_round_trip(w2)
    alphas = (full["w1_alpha"].float().view(-1), full["w2_alpha"].float().view(-1))
    expected = _mxfp8_relu2_moe_reference(inputs, w1_ref, w2_ref, alphas, expected_act)
    other = _mxfp8_relu2_moe_reference(inputs, w1_ref, w2_ref, alphas, other_act)
    norm = expected.abs().mean()
    for out in (reference, localized):
        error = ((out.float() - expected).abs().mean() / norm).item()
        other_error = ((out.float() - other).abs().mean() / norm).item()
        assert error <= 0.05, error
        assert error < 0.25 * other_error, (error, other_error)

    # A caller-provided output buffer must match the output shape and dtype.
    for bad_output, exception in (
        (
            torch.empty(
                num_tokens, 2 * hidden_size, dtype=torch.bfloat16, device="cuda"
            ),
            ValueError,
        ),
        (
            torch.empty(num_tokens, hidden_size, dtype=torch.float16, device="cuda"),
            TypeError,
        ),
    ):
        with pytest.raises(exception, match="moe_output must"):
            cute_dsl_fused_moe(
                **inputs,
                **placeholders,
                **common,
                **localized_kwargs,
                localized_options=options,
                moe_output=bad_output,
            )

    # Persistent per-domain FC1 buffers make the call capturable; replay on new data.
    buffers = _private_fc1_buffers(
        domains, num_tokens, top_k, num_experts, intermediate_size // 2
    )
    static = routed_inputs(1)
    moe_output = torch.empty(
        num_tokens, hidden_size, dtype=torch.bfloat16, device="cuda"
    )
    graph_kwargs = dict(
        **static,
        **placeholders,
        **common,
        **localized_kwargs,
        localized_options={**options, **buffers},
        moe_output=moe_output,
    )
    cute_dsl_fused_moe(**graph_kwargs)  # warm up compilation outside the capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        cute_dsl_fused_moe(**graph_kwargs)
    for seed in (2, 3):
        fresh = routed_inputs(seed)
        for key, tensor in fresh.items():
            static[key].copy_(tensor)
        moe_output.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        _assert_close_to_full_width(
            moe_output,
            cute_dsl_fused_moe(**fresh, **full_weights, **common),
            fc2_accumulator,
            top_k,
        )
    for d, out in enumerate(buffers["gemm1_out"]):
        assert domains.pointer_domain(out) == d


@cute_dsl_available
def test_sm107_gather_swiglu_can_implement_sfa_row_alignment():
    """SFA gather uses 16 B cp.async.cg copies, so scale rows must be 16 B aligned."""
    import cutlass
    from flashinfer.fused_moe.cute_dsl.rubin.blockscaled_contiguous_gather_grouped_gemm_swiglu_fusion import (
        Sm107BlockScaledContiguousGatherGroupedGemmSwigluFusionKernel as Kernel,
    )

    def check(sf_dtype, sf_vec_size: int, k: int) -> bool:
        return Kernel.can_implement(
            cutlass.Float4E2M1FN,
            cutlass.Float4E2M1FN,
            sf_dtype,
            sf_vec_size,
            cutlass.BFloat16,
            (128, 128, 128),
            (128, 128, 256),
            (1, 1),
            128,
            256,
            k,
            4,
            "k",
            "k",
            "n",
        )

    assert not check(cutlass.Float8E8M0FNU, 32, 256)
    assert check(cutlass.Float8E8M0FNU, 32, 512)
    assert not check(cutlass.Float8E4M3FN, 16, 128)
    assert check(cutlass.Float8E4M3FN, 16, 256)


@cute_dsl_available
@pytest.mark.skipif(not is_sm107(), reason="Rubin (SM107) CuTe-DSL MoE only")
def test_sm107_cute_dsl_moe_enable_pdl_false():
    """Disabling PDL must omit griddepcontrol instructions and match reference."""
    from flashinfer import cute_dsl_fused_moe

    num_tokens, hidden_size, intermediate_size = 64, 256, 512
    num_experts, top_k = 8, 2
    tensors = create_moe_tensors(
        num_tokens=num_tokens,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_experts=num_experts,
        num_local_experts=num_experts,
        top_k=top_k,
    )
    api_inputs, ref_inputs = _prepare_moe_quant_mode_inputs(tensors, "w4a4")
    common = dict(
        token_selected_experts=tensors["token_selected_experts"],
        token_final_scales=tensors["token_final_scales"],
        w1_weight=tensors["w1_weight"],
        w1_weight_sf=tensors["w1_weight_sf"],
        w1_alpha=tensors["w1_alpha"],
        w2_weight=tensors["w2_weight"],
        w2_weight_sf=tensors["w2_weight_sf"],
        w2_alpha=tensors["w2_alpha"],
        num_experts=num_experts,
        top_k=top_k,
        num_local_experts=num_experts,
        quant_mode="w4a4",
        **api_inputs,
    )
    out_no_pdl = cute_dsl_fused_moe(**common, enable_pdl=False)
    out_pdl = cute_dsl_fused_moe(**common, enable_pdl=True)
    torch.cuda.synchronize()
    ref = _compute_moe_quant_mode_reference(
        tensors,
        "w4a4",
        token_selected_experts=tensors["token_selected_experts"],
        token_final_scales=tensors["token_final_scales"],
        num_tokens=num_tokens,
        num_experts=num_experts,
        top_k=top_k,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_local_experts=num_experts,
        **ref_inputs,
    )
    _assert_moe_quant_mode_reference(out_no_pdl, ref, "w4a4")
    _assert_moe_quant_mode_reference(out_pdl, ref, "w4a4")
