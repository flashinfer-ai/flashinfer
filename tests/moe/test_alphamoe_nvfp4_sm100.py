"""Correctness and contract tests for the frozen AlphaMoE NVFP4 kernel."""

import threading

import pytest
import torch
from flashinfer.fused_moe.alphamoe_nvfp4_sm100 import prepare_nvfp4_w2_data


_SF_VEC = 16
_INTERMEDIATE_TILE = 128
_E2M1_VALUES = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


def _skip_if_not_supported() -> None:
    if not torch.cuda.is_available():
        pytest.skip("AlphaMoE NVFP4 tests require CUDA")
    capability = torch.cuda.get_device_capability()
    if capability not in {(10, 0), (10, 3)}:
        pytest.skip(f"AlphaMoE NVFP4 requires exact SM100/SM103, got {capability}")


def _make_aligned_routing_plan(
    topk_ids: torch.Tensor,
    *,
    block_m: int,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build worst-case-capacity vLLM/SGLang aligned-plan buffers."""

    m, top_k = topk_ids.shape
    sentinel = m * top_k
    flat_ids = topk_ids.reshape(-1).to(device="cpu", dtype=torch.int64)
    sorted_positions: list[int] = []
    block_experts: list[int] = []
    for expert in range(num_experts):
        positions = torch.nonzero(flat_ids == expert, as_tuple=False).flatten().tolist()
        if not positions:
            continue
        padded = ((len(positions) + block_m - 1) // block_m) * block_m
        sorted_positions.extend(positions)
        sorted_positions.extend([sentinel] * (padded - len(positions)))
        block_experts.extend([expert] * (padded // block_m))

    nonempty_experts = min(num_experts, sentinel)
    max_blocks = nonempty_experts + (sentinel - nonempty_experts) // block_m
    max_blocks = max(max_blocks, len(block_experts))
    device = topk_ids.device
    # Fill the unused capacity with valid-looking garbage. The device-side
    # extent guard, rather than an invalid index fault, must make it inert.
    sorted_token_ids = torch.zeros(
        max_blocks * block_m, dtype=torch.int32, device=device
    )
    sorted_token_ids[: len(sorted_positions)] = torch.tensor(
        sorted_positions, dtype=torch.int32, device=device
    )
    expert_ids = torch.zeros(max_blocks, dtype=torch.int32, device=device)
    expert_ids[: len(block_experts)] = torch.tensor(
        block_experts, dtype=torch.int32, device=device
    )
    num_tokens_post_padded = torch.tensor(
        [len(sorted_positions)], dtype=torch.int32, device=device
    )
    return sorted_token_ids, expert_ids, num_tokens_post_padded


def _random_nvfp4(
    leading_shape: tuple[int, ...],
    columns: int,
    *,
    generator: torch.Generator,
    min_scale_exp: float,
    max_scale_exp: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    packed = torch.randint(
        0,
        256,
        (*leading_shape, columns // 2),
        dtype=torch.uint8,
        device="cuda",
        generator=generator,
    )
    scale_exp = torch.rand(
        (*leading_shape, columns // _SF_VEC),
        dtype=torch.float32,
        device="cuda",
        generator=generator,
    )
    scale = torch.exp2(min_scale_exp + scale_exp * (max_scale_exp - min_scale_exp)).to(
        torch.float8_e4m3fn
    )
    return packed, scale.contiguous()


def _make_case(
    m: int,
    n: int,
    k: int,
    num_experts: int,
    top_k: int,
    block_m: int,
    balancedness: float,
    scaling_factor: float,
    seed: int,
) -> dict:
    generator = torch.Generator(device="cuda").manual_seed(seed)
    x, x_scale = _random_nvfp4(
        (m,),
        k,
        generator=generator,
        min_scale_exp=-3.0,
        max_scale_exp=-2.0,
    )
    w1, w1_scale = _random_nvfp4(
        (num_experts, n),
        k,
        generator=generator,
        min_scale_exp=-5.0,
        max_scale_exp=-4.0,
    )
    w2, w2_scale = _random_nvfp4(
        (num_experts, k),
        n // 2,
        generator=generator,
        min_scale_exp=-5.0,
        max_scale_exp=-4.0,
    )
    scores = torch.randn(
        (m, num_experts),
        dtype=torch.float32,
        device="cuda",
        generator=generator,
    )
    scores[:, 0] += (1.0 - balancedness) * 6.0
    topk_ids = torch.topk(scores, top_k, dim=-1).indices.to(torch.int32)
    topk_weights = torch.softmax(
        torch.randn(
            (m, top_k),
            dtype=torch.float32,
            device="cuda",
            generator=generator,
        ),
        dim=-1,
    )
    sorted_token_ids, expert_ids, num_tokens_post_padded = _make_aligned_routing_plan(
        topk_ids,
        block_m=block_m,
        num_experts=num_experts,
    )
    return {
        "M": m,
        "N": n,
        "K": k,
        "E": num_experts,
        "top_k": top_k,
        "block_m": block_m,
        "scaling_factor": scaling_factor,
        "x": x,
        "x_scale": x_scale,
        "w1": w1,
        "w1_scale": w1_scale,
        "w2": w2,
        "w2_scale": w2_scale,
        "output1_scale_gate_scalar": torch.ones(
            num_experts, dtype=torch.float32, device="cuda"
        ),
        "output1_scale_scalar": torch.ones(
            num_experts, dtype=torch.float32, device="cuda"
        ),
        "output2_scale_scalar": torch.ones(
            num_experts, dtype=torch.float32, device="cuda"
        ),
        "sorted_token_ids": sorted_token_ids,
        "expert_ids": expert_ids,
        "num_tokens_post_padded": num_tokens_post_padded,
        "topk_weights": topk_weights,
        "out": torch.zeros((m, k), dtype=torch.bfloat16, device="cuda"),
    }


def _decode_nvfp4(
    packed: torch.Tensor,
    scale: torch.Tensor,
    *,
    columns: int,
) -> torch.Tensor:
    packed_u8 = packed.view(torch.uint8)
    codes = torch.empty(
        (*packed_u8.shape[:-1], columns), dtype=torch.uint8, device=packed.device
    )
    codes[..., 0::2] = packed_u8 & 0x0F
    codes[..., 1::2] = (packed_u8 >> 4) & 0x0F
    lut = torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=packed.device)
    values = lut[codes.to(torch.int64)]
    expanded_scale = scale.float().repeat_interleave(_SF_VEC, dim=-1)[..., :columns]
    return values * expanded_scale


def _quantize_nvfp4_fused_reference(values: torch.Tensor) -> torch.Tensor:
    """Model the fused FP32 SwiGLU -> E4M3 scale -> E2M1 epilogue."""

    rows, columns = values.shape
    blocks = values.reshape(rows, columns // _SF_VEC, _SF_VEC)
    scale = (blocks.abs().amax(dim=-1) * (1.0 / 6.0)).to(torch.float8_e4m3fn).float()
    safe_scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    normalized = blocks / safe_scale[..., None]
    levels = torch.tensor(
        (
            -6.0,
            -4.0,
            -3.0,
            -2.0,
            -1.5,
            -1.0,
            -0.5,
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
        ),
        dtype=torch.float32,
        device=values.device,
    )
    nearest = (normalized[..., None] - levels).abs().argmin(dim=-1)
    return (levels[nearest] * scale[..., None]).reshape(rows, columns)


def _pair_experts(case: dict, *, plan_extent: int | None = None) -> torch.Tensor:
    m = case["M"]
    top_k = case["top_k"]
    block_m = case["block_m"]
    pair_expert = torch.full(
        (m * top_k,), -1, dtype=torch.int64, device=case["x"].device
    )
    extent = (
        int(case["num_tokens_post_padded"].item())
        if plan_extent is None
        else plan_extent
    )
    sorted_ids = case["sorted_token_ids"][:extent].to(torch.int64)
    block_experts = case["expert_ids"].to(torch.int64)
    for block in range(extent // block_m):
        pairs = sorted_ids[block * block_m : (block + 1) * block_m]
        valid = pairs < m * top_k
        pair_expert[pairs[valid]] = block_experts[block]
    return pair_expert


def _reference(
    case: dict,
    *,
    out_init: torch.Tensor | None = None,
    plan_extent: int | None = None,
) -> torch.Tensor:
    """Independent source-ordered NVFP4 oracle for the exported schedule."""

    m, n, k = case["M"], case["N"], case["K"]
    top_k = case["top_k"]
    intermediate = n // 2
    x = _decode_nvfp4(case["x"], case["x_scale"], columns=k)
    pair_expert = _pair_experts(case, plan_extent=plan_extent)
    flat_weights = case["topk_weights"].reshape(-1).float()
    output = (
        torch.zeros((m, k), dtype=torch.bfloat16, device=x.device)
        if out_init is None
        else out_init.clone()
    )

    for expert in range(case["E"]):
        pair_indices = torch.nonzero(pair_expert == expert, as_tuple=False).flatten()
        if pair_indices.numel() == 0:
            continue
        token_indices = torch.div(pair_indices, top_k, rounding_mode="floor")
        w1 = _decode_nvfp4(case["w1"][expert], case["w1_scale"][expert], columns=k)
        gate_up = torch.zeros(
            (token_indices.numel(), n), dtype=torch.float32, device=x.device
        )
        for k_base in range(0, k, 64):
            gate_up += x[token_indices, k_base : k_base + 64] @ w1[
                :, k_base : k_base + 64
            ].transpose(0, 1)
        gate, up = gate_up[:, :intermediate], gate_up[:, intermediate:]
        activated = torch.nn.functional.silu(gate) * up
        activated_dequant = _quantize_nvfp4_fused_reference(activated)
        w2 = _decode_nvfp4(
            case["w2"][expert], case["w2_scale"][expert], columns=intermediate
        )

        for intermediate_base in range(0, intermediate, _INTERMEDIATE_TILE):
            down = torch.zeros(
                (token_indices.numel(), k), dtype=torch.float32, device=x.device
            )
            for k_base in range(
                intermediate_base, intermediate_base + _INTERMEDIATE_TILE, 64
            ):
                down += activated_dequant[:, k_base : k_base + 64] @ w2[
                    :, k_base : k_base + 64
                ].transpose(0, 1)
            down *= flat_weights[pair_indices, None] * case["scaling_factor"]
            routed_bf16 = down.to(torch.bfloat16)
            output[token_indices] = (
                output[token_indices].float() + routed_bf16.float()
            ).to(torch.bfloat16)
    return output


def _assert_nvfp4_close(
    actual: torch.Tensor,
    expected: torch.Tensor,
    label: str,
) -> None:
    try:
        torch.testing.assert_close(actual, expected, atol=1.0, rtol=0.1)
    except AssertionError as error:
        raise AssertionError(f"{label}: AlphaMoE NVFP4 contract mismatch") from error


def _launch(
    case: dict,
    *,
    out: torch.Tensor | None = None,
    num_tokens_post_padded: torch.Tensor | None = None,
) -> torch.Tensor:
    from flashinfer.fused_moe import alphamoe_nvfp4_aligned_moe

    output = case["out"] if out is None else out
    result = alphamoe_nvfp4_aligned_moe(
        case["x"],
        case["x_scale"],
        case["w1"],
        case["w1_scale"],
        case["w2"],
        case["w2_scale"],
        case["output1_scale_gate_scalar"],
        case["output1_scale_scalar"],
        case["output2_scale_scalar"],
        case["sorted_token_ids"],
        case["expert_ids"],
        (
            case["num_tokens_post_padded"]
            if num_tokens_post_padded is None
            else num_tokens_post_padded
        ),
        case["topk_weights"],
        output,
        case["top_k"],
        case["block_m"],
        case["scaling_factor"],
    )
    assert result is None
    return output


# The five correctness-bearing rows in the originating kernel contract cover
# smoke, N tiling, route tails, and the K=7168 serving coordinate.
_CONTRACT_CASES = [
    ("smoke_m8_n256_e4_k256_top2", 8, 256, 256, 4, 2, 8, 1.0, 2.5, 28101),
    ("width_m8_n512_e4_k256_top2", 8, 512, 256, 4, 2, 8, 1.0, 2.5, 28102),
    ("width_m8_n1024_e4_k256_top2", 8, 1024, 256, 4, 2, 8, 1.0, 2.5, 28107),
    ("tail_m17_n256_e8_k512_top3", 17, 256, 512, 8, 3, 8, 0.8, 2.5, 28103),
    ("decode_m8_n256_e256_k7168_top8", 8, 256, 7168, 256, 8, 8, 0.8, 2.5, 28104),
]


@pytest.mark.parametrize(
    "label,m,n,k,num_experts,top_k,block_m,balancedness,scaling_factor,seed",
    _CONTRACT_CASES,
    ids=[case[0] for case in _CONTRACT_CASES],
)
def test_alphamoe_nvfp4_matches_reference(
    label,
    m,
    n,
    k,
    num_experts,
    top_k,
    block_m,
    balancedness,
    scaling_factor,
    seed,
):
    _skip_if_not_supported()
    case = _make_case(
        m,
        n,
        k,
        num_experts,
        top_k,
        block_m,
        balancedness,
        scaling_factor,
        seed,
    )
    actual = _launch(case)
    torch.cuda.synchronize()
    expected = _reference(case)
    _assert_nvfp4_close(actual, expected, label)


def test_alphamoe_nvfp4_plan_extent_and_preallocated_accumulator():
    _skip_if_not_supported()
    case = _make_case(17, 256, 512, 8, 3, 8, 0.8, 2.5, 28103)

    zero_extent = torch.zeros((1,), dtype=torch.int32, device="cuda")
    seeded = torch.full((17, 512), 3.0, dtype=torch.bfloat16, device="cuda")
    actual = _launch(
        case,
        out=seeded.clone(),
        num_tokens_post_padded=zero_extent,
    )
    torch.cuda.synchronize()
    assert torch.equal(actual, seeded), "guarded capacity blocks changed out"

    truncated = torch.tensor([case["block_m"]], dtype=torch.int32, device="cuda")
    truncated_out = torch.zeros_like(case["out"])
    actual = _launch(
        case,
        out=truncated_out,
        num_tokens_post_padded=truncated,
    )
    torch.cuda.synchronize()
    expected = _reference(case, plan_extent=case["block_m"])
    assert torch.equal(actual, expected), "truncated plan extent was not honored"

    generator = torch.Generator(device="cuda").manual_seed(28130)
    initial = torch.randn(
        (17, 512), dtype=torch.float32, device="cuda", generator=generator
    ).to(torch.bfloat16)
    actual = _launch(case, out=initial.clone())
    torch.cuda.synchronize()
    expected = _reference(case, out_init=initial)
    _assert_nvfp4_close(actual, expected, "seeded accumulator")


def test_alphamoe_nvfp4_accepts_nonoverlapping_row_strided_hidden_states():
    _skip_if_not_supported()
    case = _make_case(8, 256, 256, 4, 2, 8, 1.0, 2.5, 28131)
    packed_k = case["x"].shape[1]
    storage = torch.empty((case["M"], packed_k + 16), dtype=torch.uint8, device="cuda")
    storage[:, :packed_k].copy_(case["x"])
    case["x"] = storage[:, :packed_k]
    assert not case["x"].is_contiguous()
    assert case["x"].stride(0) % 16 == 0

    actual = _launch(case)
    torch.cuda.synchronize()
    expected = _reference(case)
    _assert_nvfp4_close(actual, expected, "row-strided hidden")


def test_alphamoe_nvfp4_rejects_invalid_host_contracts():
    _skip_if_not_supported()
    case = _make_case(8, 256, 256, 4, 2, 8, 1.0, 2.5, 28132)
    from flashinfer.fused_moe import alphamoe_nvfp4_aligned_moe

    args = [
        case["x"],
        case["x_scale"],
        case["w1"],
        case["w1_scale"],
        case["w2"],
        case["w2_scale"],
        case["output1_scale_gate_scalar"],
        case["output1_scale_scalar"],
        case["output2_scale_scalar"],
        case["sorted_token_ids"],
        case["expert_ids"],
        case["num_tokens_post_padded"],
        case["topk_weights"],
        case["out"],
        case["top_k"],
        case["block_m"],
        case["scaling_factor"],
    ]

    wrong_scale_dtype = list(args)
    wrong_scale_dtype[1] = case["x_scale"].float()
    with pytest.raises(ValueError, match="hidden_states_scale must have dtype"):
        alphamoe_nvfp4_aligned_moe(*wrong_scale_dtype)

    too_short_plan = list(args)
    too_short_plan[9] = case["sorted_token_ids"][:-1]
    with pytest.raises(ValueError, match="capacity must be at least"):
        alphamoe_nvfp4_aligned_moe(*too_short_plan)

    wrong_scale_layout = list(args)
    wrong_scale_layout[1] = case["x_scale"].reshape(-1)
    with pytest.raises(ValueError, match="must be 2D"):
        alphamoe_nvfp4_aligned_moe(*wrong_scale_layout)

    overlapping_storage = torch.empty(256, dtype=torch.uint8, device="cuda")
    overlapping = torch.as_strided(overlapping_storage, (8, 128), (16, 1))
    overlapping_args = list(args)
    overlapping_args[0] = overlapping
    with pytest.raises(ValueError, match="non-overlapping"):
        alphamoe_nvfp4_aligned_moe(*overlapping_args)

    padded_out = torch.zeros(
        (case["M"], case["K"] + 8), dtype=torch.bfloat16, device="cuda"
    )
    noncontiguous_out = padded_out[:, : case["K"]]
    assert not noncontiguous_out.is_contiguous()
    assert noncontiguous_out.data_ptr() % 16 == 0
    noncontiguous_args = list(args)
    noncontiguous_args[13] = noncontiguous_out
    with pytest.raises(ValueError, match="out must be contiguous"):
        alphamoe_nvfp4_aligned_moe(*noncontiguous_args)

    misaligned_storage = torch.empty(
        case["M"] * case["K"] + 1, dtype=torch.bfloat16, device="cuda"
    )
    misaligned_out = misaligned_storage[1:].view(case["M"], case["K"])
    assert misaligned_out.is_contiguous()
    assert misaligned_out.data_ptr() % 16 != 0
    misaligned_args = list(args)
    misaligned_args[13] = misaligned_out
    with pytest.raises(ValueError, match="16-byte aligned"):
        alphamoe_nvfp4_aligned_moe(*misaligned_args)

    misaligned_w1_storage = torch.empty(
        case["w1"].numel() + 1, dtype=torch.uint8, device="cuda"
    )
    misaligned_w1 = misaligned_w1_storage[1:].view_as(case["w1"])
    assert misaligned_w1.is_contiguous()
    assert misaligned_w1.data_ptr() % 16 != 0
    misaligned_w1_args = list(args)
    misaligned_w1_args[2] = misaligned_w1
    with pytest.raises(ValueError, match=r"gemm1_weights.*16-byte aligned"):
        alphamoe_nvfp4_aligned_moe(*misaligned_w1_args)

    aliased_storage = torch.empty(
        case["M"] * case["K"] * 2, dtype=torch.uint8, device="cuda"
    )
    aliased_x = aliased_storage[: case["M"] * (case["K"] // 2)].view(
        case["M"], case["K"] // 2
    )
    aliased_out = aliased_storage.view(torch.bfloat16).view(case["M"], case["K"])
    alias_args = list(args)
    alias_args[0] = aliased_x
    alias_args[13] = aliased_out
    with pytest.raises(RuntimeError, match="out must not overlap hidden_states"):
        alphamoe_nvfp4_aligned_moe(*alias_args)

    k128 = _make_case(8, 256, 128, 4, 2, 8, 1.0, 2.5, 28133)
    with pytest.raises(ValueError, match="must be at least 256"):
        _launch(k128)


# The 128-token batch plan: N = 256, K = 7168, 256 experts, top-8, block_m 16. Routed
# scaling 1.0 keeps the BF16 accumulation error of the 128 x 7168 output well inside the
# contract tolerance.
_FUSED_BATCH_CASE = (128, 256, 7168, 256, 8, 16, 0.8, 1.0, 28140)
_SCALE_KEYS = ("x_scale", "w1_scale", "w2_scale")


def _offset_copy(tensor: torch.Tensor, offset: int) -> torch.Tensor:
    """Contiguous copy of a one-byte-element tensor ``offset`` bytes past its allocation start."""
    assert tensor.element_size() == 1
    storage = torch.empty(tensor.numel() + 16, dtype=torch.uint8, device=tensor.device)
    flat = storage[offset : offset + tensor.numel()]
    flat.copy_(tensor.reshape(-1).view(torch.uint8))
    copy = flat.view(tensor.dtype).view(tensor.shape)
    assert copy.is_contiguous()
    assert copy.data_ptr() - storage.data_ptr() == offset
    assert copy.data_ptr() % 4 == offset % 4
    return copy


@pytest.mark.parametrize(
    "scale_offsets",
    [(0, 0, 0), (1, 0, 0), (0, 2, 3)],
    ids=["word_scales", "byte_hidden_scale", "byte_weight_scales"],
)
def test_alphamoe_nvfp4_fused_batch_scale_loads_and_output_seed(scale_offsets):
    """128-token batch plan with 4-byte aligned scale pointers and with scales at byte offsets.

    Each runs into a fresh BF16 ``out`` and into a 16-byte aligned view inside a larger
    buffer, both seeded with nonzero values: the result is the seed plus the routed sum,
    and the bytes around the view stay unchanged.
    """
    _skip_if_not_supported()
    case = _make_case(*_FUSED_BATCH_CASE)
    m, k = case["M"], case["K"]
    launch_case = dict(case)
    for name, offset in zip(_SCALE_KEYS, scale_offsets, strict=True):
        launch_case[name] = _offset_copy(case[name], offset)
    assert all(launch_case[name].data_ptr() % 4 == 0 for name in _SCALE_KEYS) == (
        scale_offsets == (0, 0, 0)
    )

    generator = torch.Generator(device="cuda").manual_seed(28141)
    initial = (
        torch.randn((m, k), dtype=torch.float32, device="cuda", generator=generator)
        * 4.0
    ).to(torch.bfloat16)
    fresh = _launch(launch_case, out=initial.clone())

    guard, sentinel = 8, -3.0
    storage = torch.full(
        (m * k + 2 * guard,), sentinel, dtype=torch.bfloat16, device="cuda"
    )
    view = storage[guard : guard + m * k].view(m, k)
    assert view.is_contiguous()
    assert view.data_ptr() % 16 == 0
    assert view.data_ptr() != storage.data_ptr()
    view.copy_(initial)
    _launch(launch_case, out=view)
    torch.cuda.synchronize()

    expected = _reference(case, out_init=initial)
    _assert_nvfp4_close(fresh, expected, "fused batch into a fresh output")
    _assert_nvfp4_close(view, expected, "fused batch into an output view")
    assert torch.all(storage[:guard] == sentinel), "bytes before the output changed"
    assert torch.all(storage[guard + m * k :] == sentinel), (
        "bytes after the output changed"
    )


# The fused-batch plan with one route per token and one 256-row W1 block: every
# output element receives exactly one route contribution, so the FP32
# accumulator is the same bits on every run.
_SINGLE_ROUTE_CASE = (128, 256, 7168, 256, 1, 16, 0.8, 1.0, 28150)


def _aligned_accumulator_of(case: dict) -> torch.Tensor:
    """The aligned op's FP32 accumulator of ``case`` from zero, with no drain."""
    from flashinfer.fused_moe.alphamoe_nvfp4_sm100 import (
        get_alphamoe_nvfp4_sm100_module,
    )

    accumulator = torch.zeros(
        (case["M"], case["K"]), dtype=torch.float32, device="cuda"
    )
    get_alphamoe_nvfp4_sm100_module().nvfp4_current_aligned_moe_op(
        case["x"],
        case["x_scale"],
        case["w1"],
        case["w1_scale"],
        case["w2"],
        case["w2_scale"],
        case["output1_scale_gate_scalar"],
        case["output1_scale_scalar"],
        case["output2_scale_scalar"],
        case["sorted_token_ids"],
        case["expert_ids"],
        case["num_tokens_post_padded"],
        case["topk_weights"],
        case["out"],
        accumulator,
        case["top_k"],
        case["block_m"],
        case["scaling_factor"],
        None,
        None,
    )
    return accumulator


def _initial_output(case: dict, seed: int, scale: float = 4.0) -> torch.Tensor:
    generator = torch.Generator(device="cuda").manual_seed(seed)
    return (
        torch.randn(
            (case["M"], case["K"]),
            dtype=torch.float32,
            device="cuda",
            generator=generator,
        )
        * scale
    ).to(torch.bfloat16)


_NEGATIVE_ZERO_BITS = -(2**31)  # FP32 -0 viewed as int32


def _is_negative_zero(buffer: torch.Tensor) -> bool:
    """Every element of the FP32 ``buffer`` is -0 (a +0 element fails)."""
    return bool(torch.all(buffer.view(torch.int32) == _NEGATIVE_ZERO_BITS))


def test_alphamoe_nvfp4_aligned_adds_the_output_last_in_fp32():
    """The aligned entry adds the caller's output once, after every route:
    out = bf16(accumulator + float32(out)), round to nearest even, bit exact."""
    _skip_if_not_supported()
    case = _make_case(*_SINGLE_ROUTE_CASE)
    accumulator = _aligned_accumulator_of(case)
    again = _aligned_accumulator_of(case)
    torch.cuda.synchronize()
    assert torch.equal(accumulator.view(torch.int32), again.view(torch.int32)), (
        "the single-route accumulator is not the same bits on every run"
    )
    assert torch.count_nonzero(accumulator) > 0
    for seed, scale in ((28151, 4.0), (28152, 1e-3)):
        initial = _initial_output(case, seed, scale)
        actual = _launch(case, out=initial.clone())
        torch.cuda.synchronize()
        expected = (accumulator + initial.float()).to(torch.bfloat16)
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16)), (
            f"output scale {scale}: not bf16(accumulator + float32(out))"
        )
        _assert_nvfp4_close(
            actual, _reference(case, out_init=initial), f"output scale {scale}"
        )


def test_alphamoe_nvfp4_aligned_accumulator_is_zero_between_calls():
    """Consecutive calls on a stream reuse one FP32 accumulator, which each call
    leaves at -0: the second call matches the first one's contract, and a call
    over an empty plan returns its output unchanged. Another stream uses its
    own accumulator."""
    _skip_if_not_supported()
    from flashinfer.fused_moe import alphamoe_nvfp4_sm100 as entry

    case = _make_case(*_FUSED_BATCH_CASE)
    m, k = case["M"], case["K"]
    initial = _initial_output(case, 28153)
    expected = _reference(case, out_init=initial)
    first = _launch(case, out=initial.clone())
    second = _launch(case, out=initial.clone())
    torch.cuda.synchronize()
    _assert_nvfp4_close(first, expected, "first call")
    _assert_nvfp4_close(second, expected, "second call")

    key = (torch.cuda.current_device(), torch.cuda.current_stream().cuda_stream)
    cached = entry._ALIGNED_ACCUMULATORS[key]
    assert cached.dtype == torch.float32 and cached.numel() >= m * k
    assert _is_negative_zero(cached), "the accumulator is not -0 after a call"

    zero_extent = torch.zeros((1,), dtype=torch.int32, device="cuda")
    unchanged = _launch(case, out=initial.clone(), num_tokens_post_padded=zero_extent)
    torch.cuda.synchronize()
    assert torch.equal(unchanged.view(torch.int16), initial.view(torch.int16)), (
        "an empty plan changed the output"
    )

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        on_side = _launch(case, out=initial.clone())
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    _assert_nvfp4_close(on_side, expected, "call on another stream")
    side_key = (torch.cuda.current_device(), side.cuda_stream)
    assert entry._ALIGNED_ACCUMULATORS[side_key] is not cached
    assert _is_negative_zero(entry._ALIGNED_ACCUMULATORS[side_key])
    assert entry._ALIGNED_ACCUMULATORS[key] is cached


def test_alphamoe_nvfp4_aligned_cuda_graph_replays_add_into_their_output():
    """A captured call takes its own zero-filled accumulator from the graph's
    pool: each replay adds the routes into the output it finds, and eager calls
    before and after the replays keep their own accumulator at -0."""
    _skip_if_not_supported()
    from flashinfer.fused_moe import alphamoe_nvfp4_sm100 as entry

    case = _make_case(*_FUSED_BATCH_CASE)
    static_out = torch.zeros(
        (case["M"], case["K"]), dtype=torch.bfloat16, device="cuda"
    )
    capture_stream = torch.cuda.Stream()
    capture_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(capture_stream):
        _launch(case, out=static_out)  # build the module and warm up eagerly
    torch.cuda.current_stream().wait_stream(capture_stream)
    torch.cuda.synchronize()
    cached = dict(entry._ALIGNED_ACCUMULATORS)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _launch(case, out=static_out)
    assert entry._ALIGNED_ACCUMULATORS.keys() == cached.keys()
    assert all(entry._ALIGNED_ACCUMULATORS[key] is cached[key] for key in cached)

    for seed in (28154, 28155):
        initial = _initial_output(case, seed)
        static_out.copy_(initial)
        graph.replay()
        torch.cuda.synchronize()
        _assert_nvfp4_close(
            static_out, _reference(case, out_init=initial), f"replay {seed}"
        )
    eager = _launch(case, out=initial.clone())
    torch.cuda.synchronize()
    _assert_nvfp4_close(
        eager, _reference(case, out_init=initial), "eager after replays"
    )
    assert all(
        _is_negative_zero(buffer) for buffer in entry._ALIGNED_ACCUMULATORS.values()
    )


def test_alphamoe_nvfp4_aligned_keeps_negative_zero_without_contributions():
    """An element no route reaches keeps its exact BF16 bits, including -0:
    the accumulator rests at -0, the additive identity, in the cached buffer
    and in the temporary of a captured call."""
    _skip_if_not_supported()
    from flashinfer.fused_moe import alphamoe_nvfp4_sm100 as entry

    case = _make_case(17, 256, 512, 8, 3, 8, 0.8, 2.5, 28103)
    m, top_k, block_m = case["M"], case["top_k"], case["block_m"]
    neg_zero = torch.full((m, case["K"]), -0.0, dtype=torch.bfloat16, device="cuda")
    assert torch.all(neg_zero.view(torch.int16) == -(2**15))
    # Warm the cached accumulator of this stream, so the calls below drain it.
    _launch(case, out=torch.zeros_like(case["out"]))
    torch.cuda.synchronize()
    key = (torch.cuda.current_device(), torch.cuda.current_stream().cuda_stream)
    assert torch.all(
        entry._ALIGNED_ACCUMULATORS[key].view(torch.int32) == _NEGATIVE_ZERO_BITS
    ), "the cached accumulator does not rest at -0"

    empty = torch.zeros((1,), dtype=torch.int32, device="cuda")
    out = _launch(case, out=neg_zero.clone(), num_tokens_post_padded=empty)
    torch.cuda.synchronize()
    assert torch.equal(out.view(torch.int16), neg_zero.view(torch.int16)), (
        "an empty plan turned -0 into +0"
    )

    # A non-empty plan: rows that no active plan entry covers keep their -0.
    extent = torch.tensor([block_m], dtype=torch.int32, device="cuda")
    active = case["sorted_token_ids"][:block_m].cpu().tolist()
    covered = {pair // top_k for pair in active if pair < m * top_k}
    rows = torch.tensor([row for row in range(m) if row not in covered], device="cuda")
    assert rows.numel() > 0
    out = _launch(case, out=neg_zero.clone(), num_tokens_post_padded=extent)
    torch.cuda.synchronize()
    assert torch.equal(out[rows].view(torch.int16), neg_zero[rows].view(torch.int16)), (
        "rows no route reaches turned -0 into +0"
    )
    _assert_nvfp4_close(
        out,
        _reference(case, out_init=neg_zero, plan_extent=block_m),
        "truncated plan over a -0 output",
    )

    # A captured call takes a temporary accumulator, filled by each replay.
    static_out = neg_zero.clone()
    capture_stream = torch.cuda.Stream()
    capture_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(capture_stream):
        _launch(case, out=static_out, num_tokens_post_padded=empty)
    torch.cuda.current_stream().wait_stream(capture_stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _launch(case, out=static_out, num_tokens_post_padded=empty)
    static_out.copy_(neg_zero)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(static_out.view(torch.int16), neg_zero.view(torch.int16)), (
        "a captured empty plan turned -0 into +0"
    )


def test_alphamoe_nvfp4_aligned_accumulator_cache_is_bounded():
    """Calls on many streams keep accumulators for at most
    ``_ALIGNED_ACCUMULATOR_STREAMS`` streams per device; a stream whose buffer
    was released takes a fresh one and returns the contract result."""
    _skip_if_not_supported()
    from flashinfer.fused_moe import alphamoe_nvfp4_sm100 as entry

    limit = getattr(entry, "_ALIGNED_ACCUMULATOR_STREAMS", 32)
    case = _make_case(*_FUSED_BATCH_CASE)
    initial = _initial_output(case, 28156)
    expected = _reference(case, out_init=initial)
    zero_extent = torch.zeros((1,), dtype=torch.int32, device="cuda")
    device = torch.cuda.current_device()
    # The pool hands out 32 streams per priority, in turn: two priorities give
    # more distinct streams than the limit.
    streams, handles = [], set()
    for priority in (0, -1):
        for _ in range(32):
            stream = torch.cuda.Stream(priority=priority)
            if stream.cuda_stream not in handles:
                handles.add(stream.cuda_stream)
                streams.append(stream)
    streams = streams[: limit + 8]
    assert len(streams) > limit
    _launch(case, out=initial.clone())
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    for stream in streams:
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            out = _launch(case, out=initial.clone(), num_tokens_post_padded=zero_extent)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        assert torch.equal(out.view(torch.int16), initial.view(torch.int16))
        del out
    held = [key for key in entry._ALIGNED_ACCUMULATORS if key[0] == device]
    assert len(held) <= limit, f"{len(held)} cached accumulators on one device"
    nbytes = 4 * case["M"] * case["K"]
    assert torch.cuda.memory_allocated() - base <= limit * nbytes + (1 << 20)

    first = streams[0]
    assert (device, first.cuda_stream) not in entry._ALIGNED_ACCUMULATORS
    first.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(first):
        again = _launch(case, out=initial.clone())
    torch.cuda.current_stream().wait_stream(first)
    torch.cuda.synchronize()
    _assert_nvfp4_close(again, expected, "call on a released stream")
    assert all(
        _is_negative_zero(buffer) for buffer in entry._ALIGNED_ACCUMULATORS.values()
    )


def _on_per_thread_stream(device: int, body, errors: list) -> None:
    """Run ``body`` on this host thread with cudaStreamPerThread current."""
    from flashinfer.fused_moe import alphamoe_nvfp4_sm100 as entry

    try:
        per_thread = torch.cuda.ExternalStream(
            entry._CUDA_STREAM_PER_THREAD, device=device
        )
        with torch.cuda.device(device), torch.cuda.stream(per_thread):
            body()
    except BaseException as error:  # reported by the main thread
        errors.append(error)


def test_alphamoe_nvfp4_aligned_per_thread_stream_keeps_no_accumulator():
    """cudaStreamPerThread names a different queue on each host thread, so a
    call on it takes a per-call accumulator and leaves no cache entry."""
    _skip_if_not_supported()
    from flashinfer.fused_moe import alphamoe_nvfp4_sm100 as entry

    device = torch.cuda.current_device()
    case = _make_case(*_FUSED_BATCH_CASE)
    initial = _initial_output(case, 28157)
    expected = _reference(case, out_init=initial)
    out = initial.clone()
    torch.cuda.synchronize()
    entry._ALIGNED_ACCUMULATORS.pop((device, entry._CUDA_STREAM_PER_THREAD), None)
    errors: list = []

    def body() -> None:
        _launch(case, out=out)
        torch.cuda.current_stream().synchronize()

    worker = threading.Thread(target=_on_per_thread_stream, args=(device, body, errors))
    worker.start()
    worker.join()
    if errors:
        raise errors[0]
    torch.cuda.synchronize()
    assert (device, entry._CUDA_STREAM_PER_THREAD) not in entry._ALIGNED_ACCUMULATORS
    _assert_nvfp4_close(out, expected, "call on the per-thread stream")


def test_alphamoe_nvfp4_drain_accumulator_rejects_overlapping_tensors():
    """The raw drain op refuses an accumulator that overlaps ``out``; disjoint
    tensors drain to out = bf16(accumulator + float32(out)) and leave the
    accumulator at -0."""
    _skip_if_not_supported()
    from flashinfer.fused_moe.alphamoe_nvfp4_sm100 import (
        get_alphamoe_nvfp4_sm100_module,
    )

    drain = get_alphamoe_nvfp4_sm100_module().nvfp4_drain_accumulator_op
    m, k = 16, 256
    storage = torch.zeros(4 * m * k, dtype=torch.uint8, device="cuda")
    aliased_accumulator = storage.view(torch.float32).view(m, k)
    aliased_out = storage[: 2 * m * k].view(torch.bfloat16).view(m, k)
    with pytest.raises(RuntimeError, match="accumulator must not overlap out"):
        drain(aliased_accumulator, aliased_out)
    torch.cuda.synchronize()

    generator = torch.Generator(device="cuda").manual_seed(28159)
    accumulator = torch.randn(
        (m, k), dtype=torch.float32, device="cuda", generator=generator
    )
    out = torch.randn(
        (m, k), dtype=torch.float32, device="cuda", generator=generator
    ).to(torch.bfloat16)
    expected = (accumulator + out.float()).to(torch.bfloat16)
    drain(accumulator, out)
    torch.cuda.synchronize()
    assert torch.equal(out.view(torch.int16), expected.view(torch.int16))
    assert torch.all(accumulator.view(torch.int32) == _NEGATIVE_ZERO_BITS)


# ---------------------------------------------------------------------------
# Deferred finalize (complete routes): identical arithmetic, BF16 caller seed.
# ---------------------------------------------------------------------------

_COMPLETE_E, _COMPLETE_N, _COMPLETE_K, _COMPLETE_TOP_K, _COMPLETE_BLOCK_M = (
    256,
    1024,
    6144,
    8,
    8,
)


def _complete_route_workspaces(m: int) -> dict:
    """Fresh caller-owned routing workspaces of the complete-route geometry for ``m`` tokens."""
    device = torch.device("cuda")
    pairs = m * _COMPLETE_TOP_K
    raw_capacity = (
        pairs * _COMPLETE_BLOCK_M
        if pairs < _COMPLETE_E + 1
        else pairs + (_COMPLETE_E + 1) * (_COMPLETE_BLOCK_M - 1)
    )
    expert_capacity = (raw_capacity + _COMPLETE_BLOCK_M - 1) // _COMPLETE_BLOCK_M
    return dict(
        sorted_token_ids=torch.empty(
            (expert_capacity * _COMPLETE_BLOCK_M,), dtype=torch.int32, device=device
        ),
        expert_ids=torch.empty((expert_capacity,), dtype=torch.int32, device=device),
        num_tokens_post_padded=torch.empty((1,), dtype=torch.int32, device=device),
        cumsum_buffer=torch.empty((_COMPLETE_E + 2,), dtype=torch.int32, device=device),
    )


def _complete_route_case(m: int, seed: int, *, prepared_data: bool):
    from flashinfer.fused_moe import alphamoe_nvfp4_sm100 as api

    generator = torch.Generator(device="cuda").manual_seed(seed)
    device = torch.device("cuda")

    def u8(*shape):
        return torch.randint(
            0, 256, shape, dtype=torch.uint8, device=device, generator=generator
        )

    def e4m3(*shape):
        return (torch.rand(shape, device=device, generator=generator) * 0.75 + 0.25).to(
            torch.float8_e4m3fn
        )

    x = u8(m, _COMPLETE_K // 2)
    x_scale = e4m3(m, _COMPLETE_K // 16)
    w1 = u8(_COMPLETE_E, _COMPLETE_N, _COMPLETE_K // 2)
    w1_scale = e4m3(_COMPLETE_E, _COMPLETE_N, _COMPLETE_K // 16)
    w2 = u8(_COMPLETE_E, _COMPLETE_K, _COMPLETE_N // 4)
    w2_scale = e4m3(_COMPLETE_E, _COMPLETE_K, _COMPLETE_N // 32)
    scalar = lambda: (
        torch.rand((_COMPLETE_E,), device=device, generator=generator) * 0.5 + 0.5
    )
    logits = torch.rand((m, _COMPLETE_E), device=device, generator=generator)
    topk_weights, topk_ids = torch.topk(logits, _COMPLETE_TOP_K, dim=-1)
    topk_weights = (
        (topk_weights / topk_weights.sum(dim=-1, keepdim=True)).float().contiguous()
    )
    topk_ids = topk_ids.to(torch.int32).contiguous()
    case = dict(
        hidden_states=x,
        hidden_states_scale=x_scale,
        gemm1_weights=w1,
        gemm1_weights_scale=w1_scale,
        gemm2_weights=w2,
        gemm2_weights_scale=w2_scale,
        output1_scale_gate_scalar=scalar(),
        output1_scale_scalar=scalar(),
        output2_scale_scalar=scalar(),
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        top_k=_COMPLETE_TOP_K,
        block_m=_COMPLETE_BLOCK_M,
        routed_scaling_factor=1.0,
        w1_scale_prepared=api.prepare_nvfp4_w1_scales(w1_scale),
        w2_scale_prepared=api.prepare_nvfp4_w2_scales(w2_scale),
        w1_data_prepared=api.prepare_nvfp4_w1_data(w1) if prepared_data else None,
        w2_data_prepared=api.prepare_nvfp4_w2_data(w2) if prepared_data else None,
        w2_data_prepared_k256=api.prepare_nvfp4_w2_data_k256(w2)
        if prepared_data
        else None,
        w2_scale_prepared_k256=api.prepare_nvfp4_w2_scales_k256(w2_scale)
        if prepared_data
        else None,
        w1_scale_prepared_interleaved=api.prepare_nvfp4_w1_scales_interleaved(w1_scale)
        if prepared_data
        else None,
    )
    seed_out = torch.randn((m, _COMPLETE_K), device=device, generator=generator).to(
        torch.bfloat16
    )

    def workspaces():
        return _complete_route_workspaces(m)

    return case, seed_out, workspaces


@pytest.mark.parametrize(
    "m,prepared_data,expected_route",
    [
        (1, False, 1),
        (4, False, 8),
        (8, False, 2),
        (8, True, 9),
        (16, False, 7),
        (16, True, 9),
        (128, False, 3),
    ],
    ids=[
        "m1_route1",
        "m4_route8",
        "m8_route2",
        "m8_route9",
        "m16_route7",
        "m16_route9",
        "m128_route3_not_deferrable",
    ],
)
def test_alphamoe_nvfp4_deferred_finalize_matches_routed(
    m, prepared_data, expected_route
):
    _skip_if_not_supported()
    from flashinfer.fused_moe import alphamoe_nvfp4_sm100 as api

    case, seed_out, workspaces = _complete_route_case(
        m, 4020 + m, prepared_data=prepared_data
    )
    route_id = api._alphamoe_complete_route_id(
        case["hidden_states"],
        case["hidden_states_scale"],
        case["gemm1_weights"],
        case["gemm1_weights_scale"],
        case["gemm2_weights_scale"],
        case["topk_ids"],
        seed_out,
        case["top_k"],
        case["block_m"],
        case["w1_scale_prepared"],
        case["w1_data_prepared"],
        w1_scale_prepared_interleaved=case.get("w1_scale_prepared_interleaved"),
        w2_scale_prepared=case["w2_scale_prepared"],
        w2_data_prepared=case["w2_data_prepared"],
    )
    assert route_id == expected_route, route_id

    if expected_route in (1, 2, 7, 8, 9):
        # Deferrable routes: the BF16-seed finalize equals the seeded routed entry bitwise.
        reference = api.alphamoe_nvfp4_routed_moe(
            out=seed_out.clone(), **workspaces(), **case
        )
    else:
        # Other routes keep the zero-seeded routed result and add it to the seed afterwards
        # (the same arithmetic the separate model-side add performs today).
        reference = seed_out.clone()
        reference.add_(
            api.alphamoe_nvfp4_routed_moe(
                out=torch.zeros_like(seed_out), **workspaces(), **case
            )
        )
    torch.cuda.synchronize()

    work = torch.full(
        (m, _COMPLETE_K), float("nan"), dtype=torch.bfloat16, device="cuda"
    )
    deferred = api.alphamoe_nvfp4_routed_moe_deferred(out=work, **workspaces(), **case)
    assert deferred.route_id == expected_route
    assert deferred.deferred == (expected_route in (1, 2, 7, 8, 9))
    in_place = seed_out.clone()
    returned = api.alphamoe_nvfp4_finalize_deferred(deferred, in_place)
    torch.cuda.synchronize()
    assert returned.data_ptr() == in_place.data_ptr()
    assert torch.equal(in_place, reference), (
        "in-place deferred finalize differs from the routed entry"
    )
    if deferred.deferred:
        assert torch.isnan(work.float()).all(), (
            "deferred routes must not touch the output workspace"
        )

    deferred = api.alphamoe_nvfp4_routed_moe_deferred(out=work, **workspaces(), **case)
    separate = torch.empty_like(seed_out)
    api.alphamoe_nvfp4_finalize_deferred(deferred, seed_out, separate)
    torch.cuda.synchronize()
    assert torch.equal(separate, reference), (
        "separate-output deferred finalize differs from the routed entry"
    )

    with pytest.raises(ValueError):
        api.alphamoe_nvfp4_finalize_deferred(deferred, seed_out.float())


def test_prepare_nvfp4_w2_data_is_a_panel_permutation():
    experts, k, packed_n = 3, 256, 128
    w2 = torch.randint(0, 256, (experts, k, packed_n), dtype=torch.uint8)
    prepared = prepare_nvfp4_w2_data(w2)
    blocks = packed_n // 64
    assert prepared.shape == (experts * (k // 128) * blocks, 128, 64)
    for e in range(experts):
        for ob in range(k // 128):
            for j in range(blocks):
                panel = prepared[(e * (k // 128) + ob) * blocks + j]
                assert torch.equal(
                    panel, w2[e, ob * 128 : (ob + 1) * 128, j * 64 : (j + 1) * 64]
                )
    with pytest.raises(ValueError):
        prepare_nvfp4_w2_data(w2[:, :100].contiguous())
    with pytest.raises(TypeError):
        prepare_nvfp4_w2_data(w2.view(torch.int8))


def _token_tile_route_case(m: int, seed: int):
    case, seed_out, workspaces = _complete_route_case(m, seed, prepared_data=True)
    general = dict(case)
    general["w2_data_prepared_k256"] = None
    general["w2_scale_prepared_k256"] = None
    return case, general, seed_out, workspaces


@pytest.mark.parametrize("m", [1000, 4096], ids=["m1000", "m4096"])
def test_alphamoe_nvfp4_token_tile_route_matches_general(m):
    """Route 16 (token tiles) equals the general route-6 path bit for bit, in both accumulate forms."""
    _skip_if_not_supported()
    from flashinfer.fused_moe import alphamoe_nvfp4_sm100 as api

    case, general, seed_out, workspaces = _token_tile_route_case(m, 4200 + m)
    route_id = api._alphamoe_complete_route_id(
        case["hidden_states"],
        case["hidden_states_scale"],
        case["gemm1_weights"],
        case["gemm1_weights_scale"],
        case["gemm2_weights_scale"],
        case["topk_ids"],
        seed_out,
        case["top_k"],
        case["block_m"],
        case["w1_scale_prepared"],
        case["w1_data_prepared"],
        w1_scale_prepared_interleaved=case.get("w1_scale_prepared_interleaved"),
        w2_scale_prepared=case["w2_scale_prepared"],
        w2_data_prepared=case["w2_data_prepared"],
        w2_data_prepared_k256=case["w2_data_prepared_k256"],
        w2_scale_prepared_k256=case["w2_scale_prepared_k256"],
    )
    assert route_id == 16, route_id
    general_route = api._alphamoe_complete_route_id(
        general["hidden_states"],
        general["hidden_states_scale"],
        general["gemm1_weights"],
        general["gemm1_weights_scale"],
        general["gemm2_weights_scale"],
        general["topk_ids"],
        seed_out,
        general["top_k"],
        general["block_m"],
        general["w1_scale_prepared"],
        general["w1_data_prepared"],
        w1_scale_prepared_interleaved=general.get("w1_scale_prepared_interleaved"),
        w2_scale_prepared=general["w2_scale_prepared"],
        w2_data_prepared=general["w2_data_prepared"],
    )
    assert general_route == 6, general_route

    direct = torch.full_like(seed_out, float("nan"))
    api.alphamoe_nvfp4_routed_moe(out=direct, accumulate=False, **workspaces(), **case)
    reference = torch.zeros_like(seed_out)
    api.alphamoe_nvfp4_routed_moe(out=reference, **workspaces(), **general)
    torch.cuda.synchronize()
    assert torch.isfinite(direct.float()).all()
    assert torch.equal(direct, reference), (
        "token-tile route differs from the general route (accumulate=False)"
    )

    seeded = seed_out.clone()
    api.alphamoe_nvfp4_routed_moe(out=seeded, **workspaces(), **case)
    seeded_reference = seed_out.clone()
    api.alphamoe_nvfp4_routed_moe(out=seeded_reference, **workspaces(), **general)
    torch.cuda.synchronize()
    assert torch.equal(seeded, seeded_reference), (
        "token-tile route differs from the general route (accumulate=True)"
    )


def test_prepare_nvfp4_w2_data_k256_is_a_panel_permutation():
    from flashinfer.fused_moe.alphamoe_nvfp4_sm100 import prepare_nvfp4_w2_data_k256

    experts, k, packed_n = 3, 256, 256
    w2 = torch.randint(0, 256, (experts, k, packed_n), dtype=torch.uint8)
    prepared = prepare_nvfp4_w2_data_k256(w2)
    chunks = packed_n // 128
    assert prepared.shape == (experts * (k // 128) * chunks, 128, 128)
    for e in range(experts):
        for ob in range(k // 128):
            for j in range(chunks):
                panel = prepared[(e * (k // 128) + ob) * chunks + j]
                assert torch.equal(
                    panel, w2[e, ob * 128 : (ob + 1) * 128, j * 128 : (j + 1) * 128]
                )
    with pytest.raises(ValueError):
        prepare_nvfp4_w2_data_k256(w2[:, :100].contiguous())
    with pytest.raises(ValueError):
        prepare_nvfp4_w2_data_k256(w2[:, :, :64].contiguous())
    with pytest.raises(TypeError):
        prepare_nvfp4_w2_data_k256(w2.view(torch.int8))


def test_prepare_nvfp4_w2_scales_k256_matches_w1_panel_layout():
    from flashinfer.fused_moe.alphamoe_nvfp4_sm100 import (
        prepare_nvfp4_w1_scales,
        prepare_nvfp4_w2_scales_k256,
    )

    experts, k, scale_columns = 3, 256, 32
    w2_scale = torch.randint(
        0, 256, (experts, k, scale_columns), dtype=torch.uint8
    ).view(torch.float8_e4m3fn)
    prepared = prepare_nvfp4_w2_scales_k256(w2_scale)
    assert prepared.shape == (experts * (k // 128) * (scale_columns // 16), 16, 128)
    assert prepared.dtype == torch.uint8
    assert torch.equal(prepared, prepare_nvfp4_w1_scales(w2_scale))
    with pytest.raises(ValueError):
        prepare_nvfp4_w2_scales_k256(w2_scale[:, :100].contiguous())
    with pytest.raises(TypeError):
        prepare_nvfp4_w2_scales_k256(w2_scale.view(torch.uint8))


@pytest.mark.parametrize("block_m", [8, 16], ids=["block8", "block16"])
def test_alphamoe_nvfp4_aligned_moe_negative_expert_ids(block_m: int):
    """Unrouted (-1) entries in topk_ids / expert_ids must not index scale
    buffers at -1 or accumulate expert 0 onto unrouted token slots (#11326)."""
    _skip_if_not_supported()
    from flashinfer.fused_moe import alphamoe_nvfp4_sm100 as api

    # 1. Decode path via alphamoe_nvfp4_align_and_seed_output (M=1 and M=8).
    for m in (1, 8):
        n, k, num_experts, top_k = 256, 256, 256, 8
        case = _make_case(
            f"neg_decode_m{m}_b{block_m}",
            m,
            n,
            k,
            num_experts,
            top_k,
            block_m,
            1.0,
            2.5,
            29300 + m + block_m,
        )
        ids = torch.arange(m * top_k, dtype=torch.int32, device="cuda").reshape(
            m, top_k
        )
        ids %= num_experts
        ids[0, -1] = -1
        if m == 8:
            ids[3, :] = -1
            ids[5, ::2] = -1

        pairs = ids.numel()
        sorted_ids = torch.zeros(pairs * block_m, dtype=torch.int32, device="cuda")
        expert_ids = torch.zeros(pairs, dtype=torch.int32, device="cuda")
        num_padded = torch.zeros(1, dtype=torch.int32, device="cuda")
        cumsum = torch.zeros(num_experts + 2, dtype=torch.int32, device="cuda")
        neg_zero_out = torch.full((m, k), -0.0, dtype=torch.bfloat16, device="cuda")
        seeded_acc = torch.zeros((m, k), dtype=torch.float32, device="cuda")

        api.alphamoe_nvfp4_align_and_seed_output(
            ids,
            num_experts + 1,
            block_m,
            sorted_ids,
            expert_ids,
            num_padded,
            cumsum,
            neg_zero_out,
            seeded_acc,
        )
        case["sorted_token_ids"] = sorted_ids
        case["expert_ids"] = expert_ids
        case["num_tokens_post_padded"] = num_padded
        # Give unrouted slots large weights so accidental expert-0 execution fails.
        case["topk_weights"] = torch.where(
            ids < 0,
            torch.full_like(case["topk_weights"], 10.0),
            case["topk_weights"],
        )

        actual = neg_zero_out.clone()
        _launch(case, out=actual)
        torch.cuda.synchronize()

        expected = _reference(case, out_init=neg_zero_out)
        _assert_nvfp4_close(
            actual, expected, f"aligned_moe negative expert_ids m={m} block={block_m}"
        )
        if m == 8:
            assert torch.equal(
                actual[3].view(torch.int16), neg_zero_out[3].view(torch.int16)
            ), "all--1 row did not preserve -0.0 seed"

    # 2. Batch Family B path (M=64) with explicit -1 blocks before expert 0.
    batch_case = _make_case(
        f"neg_batch_m64_b{block_m}",
        64,
        256,
        256,
        8,
        2,
        block_m,
        1.0,
        2.5,
        29400 + block_m,
    )
    # Prefix two -1 route blocks carrying real pair indices before valid blocks.
    old_extent = int(batch_case["num_tokens_post_padded"].item())
    sentinel = batch_case["M"] * batch_case["top_k"]
    neg_pairs = torch.full((2 * block_m,), sentinel, dtype=torch.int32, device="cuda")
    neg_pairs[0] = 0
    neg_pairs[block_m] = 1
    active_sorted = batch_case["sorted_token_ids"][:old_extent].clone()
    active_sorted = torch.where(
        (active_sorted == 0) | (active_sorted == 1),
        torch.full_like(active_sorted, sentinel),
        active_sorted,
    )
    batch_case["sorted_token_ids"] = torch.cat(
        [neg_pairs, active_sorted, batch_case["sorted_token_ids"][old_extent:]]
    )
    batch_case["expert_ids"] = torch.cat(
        [
            torch.full((2,), -1, dtype=torch.int32, device="cuda"),
            batch_case["expert_ids"],
        ]
    )
    batch_case["num_tokens_post_padded"] = torch.tensor(
        [old_extent + 2 * block_m], dtype=torch.int32, device="cuda"
    )
    batch_case["topk_weights"].reshape(-1)[:2] = 10.0

    batch_init = _initial_output(batch_case, 29450 + block_m)
    batch_actual = _launch(batch_case, out=batch_init.clone())
    torch.cuda.synchronize()
    _assert_nvfp4_close(
        batch_actual,
        _reference(batch_case, out_init=batch_init),
        f"batch aligned_moe negative expert_ids block={block_m}",
    )


@pytest.mark.parametrize(
    "m,prepared_data",
    [(1, False), (8, True), (128, False), (1000, True)],
    ids=["m1", "m8_prepared", "m128", "m1000_token_tile"],
)
def test_alphamoe_nvfp4_routed_moe_negative_topk_ids(m: int, prepared_data: bool):
    """Routed NVFP4 entrypoints (including compact-owner and token-tile routes)
    must skip negative topk_ids without out-of-bounds scale reads (#11326)."""
    _skip_if_not_supported()
    from flashinfer.fused_moe import alphamoe_nvfp4_sm100 as api

    if m == 1000:
        case, general, seed_out, workspaces = _token_tile_route_case(m, 4500 + m)
        case["topk_ids"][:, -1] = -1
        case["topk_ids"][0, :] = -1
        case["topk_weights"][:, -1] = 10.0
        general["topk_ids"] = case["topk_ids"].clone()
        general["topk_weights"] = case["topk_weights"].clone()

        out_tile = seed_out.clone()
        api.alphamoe_nvfp4_routed_moe(out=out_tile, **workspaces(), **case)
        out_general = seed_out.clone()
        api.alphamoe_nvfp4_routed_moe(out=out_general, **workspaces(), **general)
        torch.cuda.synchronize()
        assert torch.isfinite(out_tile.float()).all()
        assert torch.equal(out_tile, out_general)
        assert torch.equal(out_tile[0].view(torch.int16), seed_out[0].view(torch.int16))
        return

    case, seed_out, workspaces = _complete_route_case(
        m, 4600 + m, prepared_data=prepared_data
    )
    zero_equiv = dict(case)
    neg_ids = case["topk_ids"].clone()
    neg_weights = case["topk_weights"].clone()
    neg_ids[:, -1] = -1
    neg_weights[:, -1] = 10.0
    if m >= 8:
        neg_ids[2, :] = -1
        neg_weights[2, :] = 10.0
    case["topk_ids"] = neg_ids
    case["topk_weights"] = neg_weights

    # Equivalent valid routing with 0 weight on those slots must match closely.
    zero_equiv["topk_ids"] = torch.where(
        neg_ids < 0, torch.zeros_like(neg_ids), neg_ids
    )
    zero_equiv["topk_weights"] = torch.where(
        neg_ids < 0, torch.zeros_like(neg_weights), neg_weights
    )

    actual = seed_out.clone()
    api.alphamoe_nvfp4_routed_moe(out=actual, **workspaces(), **case)
    expected = seed_out.clone()
    api.alphamoe_nvfp4_routed_moe(out=expected, **workspaces(), **zero_equiv)
    torch.cuda.synchronize()
    assert torch.isfinite(actual.float()).all()
    _assert_nvfp4_close(actual, expected, f"routed_moe negative topk_ids m={m}")
    if m >= 8:
        assert torch.equal(actual[2].view(torch.int16), seed_out[2].view(torch.int16))
