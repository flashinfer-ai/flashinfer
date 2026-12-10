"""Stage checks for packed PRQ2 BF16 prefill with ReLU squared.

The projection interval is an explicit validation budget, not an ISA guarantee.
Routing and the final reduction must match exactly. Call before scratch reuse.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch


def _finite(name: str, value: torch.Tensor) -> None:
    if not bool(torch.isfinite(value).all()):
        raise AssertionError(f"{name} contains nonfinite values")


@torch.inference_mode()
def projection_interval(
    inputs: torch.Tensor, weight: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return outward FP32 endpoints for a BF16-input projection.

    The budget is K*eps32/(1-K*eps32)*sumabs, with eps32=2**-23.
    It allows two conventional FP32 dot errors and sumabs rounding under
    ordinary rounding assumptions. MMA internal rounding is not specified.
    This check does not establish a universal subnormal or overflow contract.
    """
    if (
        inputs.ndim != 2
        or weight.ndim != 2
        or inputs.shape[1] != weight.shape[1]
        or inputs.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or inputs.device != weight.device
    ):
        raise ValueError("projection requires compatible BF16 matrices on one device")
    k = inputs.shape[1]
    scaled_epsilon = k * 2.0**-23
    if not 0 < scaled_epsilon < 1:
        raise ValueError("projection width must satisfy 0 < K*2**-23 < 1")
    if inputs.is_cuda and torch.backends.cuda.matmul.fp32_precision == "tf32":
        raise ValueError("projection validation requires TF32 disabled")
    _finite("projection inputs", inputs)
    _finite("projection weight", weight)
    left, right = inputs.float(), weight.float()
    center = left @ right.T
    sumabs = left.abs() @ right.abs().T
    _finite("projection center", center)
    _finite("projection sumabs", sumabs)
    error = sumabs.double() * (scaled_epsilon / (1 - scaled_epsilon))
    lower = torch.nextafter(
        (center.double() - error).float(), torch.full_like(center, -torch.inf)
    )
    upper = torch.nextafter(
        (center.double() + error).float(), torch.full_like(center, torch.inf)
    )
    _finite("projection lower endpoint", lower)
    _finite("projection upper endpoint", upper)
    return lower, upper


def _check_interval(
    name: str, actual: torch.Tensor, lower: torch.Tensor, upper: torch.Tensor
) -> float:
    _finite(name, actual)
    _finite(f"{name} lower endpoint", lower)
    _finite(f"{name} upper endpoint", upper)
    outside = (actual < lower) | (actual > upper)
    if bool(outside.any()):
        index = tuple(outside.nonzero()[0].tolist())
        raise AssertionError(
            f"{name}: {int(outside.sum())} values outside the stage interval; "
            f"first index={index}, actual={actual[index].item()}, "
            f"interval=[{lower[index].item()}, {upper[index].item()}]"
        )
    return float((upper.float() - lower.float()).max())


def check_packed_routes(
    binding: object, ids: torch.Tensor, num_experts: int
) -> dict[str, object]:
    """Check current packed routing buffers within their initialized capacity."""
    fused_launch = getattr(binding, "fused_launch", None)
    block_size = getattr(fused_launch, "moe_block_size", None)
    if not isinstance(block_size, int) or block_size <= 0:
        raise ValueError("packed routing requires a positive block size")
    planned_block_size = getattr(binding, "route_block_size_m", None)
    launches = getattr(binding, "route_pack_launches", None)
    if (
        getattr(launches, "block_size", None) != block_size
        or getattr(launches, "num_experts", None) != num_experts
        or (planned_block_size is not None and planned_block_size != block_size)
        or getattr(launches, "numel_capacity", 0) < ids.numel()
    ):
        raise ValueError("packed routing launch geometry differs from the binding")
    names = (
        "packed_route_indices",
        "block_expert_ids",
        "packed_route_count",
        "expert_counts",
        "expert_offsets",
    )
    host = {}
    for name in names:
        value = getattr(binding, name, None)
        if (
            not isinstance(value, torch.Tensor)
            or value.dtype != torch.int32
            or value.ndim != 1
            or value.device != ids.device
        ):
            raise ValueError(f"{name} must be an int32 vector on the input device")
        host[name] = value.cpu().long()
    flat_ids = ids.cpu().reshape(-1).long()
    routes = flat_ids.numel()
    counts = torch.bincount(flat_ids, minlength=num_experts)
    padded = ((counts + block_size - 1) // block_size) * block_size
    ends = padded.cumsum(0)
    starts = ends - padded
    total = int(ends[-1])
    if not torch.equal(host["expert_counts"], counts):
        raise AssertionError("packed expert counts differ from the input routes")
    expected_offsets = torch.cat((starts + counts, ends[-1:]))
    if not torch.equal(host["expert_offsets"], expected_offsets):
        raise AssertionError("packed expert offsets differ after route insertion")
    if not torch.equal(host["packed_route_count"], torch.tensor([total])):
        raise AssertionError("packed route count differs from the padded count")

    route_capacity = getattr(launches, "max_packed_routes", 0)
    block_capacity = getattr(launches, "max_route_blocks", 0)
    if (
        route_capacity <= 0
        or block_capacity <= 0
        or host["packed_route_indices"].numel() < route_capacity
        or host["block_expert_ids"].numel() < block_capacity
    ):
        raise ValueError("packed routing buffers do not cover the launch capacity")
    # The arena can exceed this launch's initialized capacity.
    packed = host["packed_route_indices"][:route_capacity]
    blocks = host["block_expert_ids"][:block_capacity]
    if packed.numel() < total or blocks.numel() < total // block_size:
        raise AssertionError("packed routing storage is too small")
    expected_blocks = torch.repeat_interleave(
        torch.arange(num_experts), padded // block_size
    )
    if not torch.equal(blocks[: expected_blocks.numel()], expected_blocks):
        raise AssertionError("packed block expert IDs differ")
    if bool((blocks[expected_blocks.numel() :] != -1).any()):
        raise AssertionError("unused block expert IDs must equal -1")
    if bool((packed[total:] != routes).any()):
        raise AssertionError("unused packed routes must contain the live sentinel")
    for expert in range(num_experts):
        start, count, end = int(starts[expert]), int(counts[expert]), int(ends[expert])
        expected = (flat_ids == expert).nonzero().flatten()
        if not torch.equal(packed[start : start + count].sort().values, expected):
            raise AssertionError(f"expert {expert}: packed route membership differs")
        if bool((packed[start + count : end] != routes).any()):
            raise AssertionError(f"expert {expert}: packed padding differs")
    return {
        "exact": True,
        "live_routes": routes,
        "padded_routes": total,
        "blocks": int(expected_blocks.numel()),
        "block_size": block_size,
        "initialized_route_capacity": route_capacity,
        "initialized_block_capacity": block_capacity,
    }


@torch.inference_mode()
def check_prefill_stages(
    binding: object,
    x: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    actual: torch.Tensor,
    decode: Callable[[int], tuple[torch.Tensor, torch.Tensor]],
    *,
    num_experts: int,
    intermediate_size: int,
) -> dict[str, object]:
    """Check every retained stage value and exact packed routing/reduction.

    ``decode`` must independently decode each expert into BF16 up/down weights.
    FC2 uses the actual saved FC1 activation. Reference FC1 error is not reused.
    Scratch combines FC1 with activation and FC2 with route weighting.
    Thus, this check does not isolate those internal boundaries.
    Cache equality and whole-layer reference metrics remain caller checks.
    """
    if num_experts <= 0 or intermediate_size <= 0 or x.ndim != 2:
        raise ValueError("expert count, intermediate size, and input shape are invalid")
    m, hidden = x.shape
    if m <= 0 or hidden <= 0 or ids.ndim != 2 or ids.shape[0] != m:
        raise ValueError("input and route shapes are incompatible")
    topk = ids.shape[1]
    if topk <= 0 or ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("routes require a positive top-k and integer IDs")
    if x.dtype != torch.bfloat16 or actual.dtype != torch.bfloat16:
        raise ValueError("input and output must use BF16")
    if actual.shape != x.shape or weights.shape != ids.shape:
        raise ValueError("output or route-weight shape differs")
    if weights.dtype != torch.float32:
        raise ValueError("route weights must use FP32")
    if any(value.device != x.device for value in (ids, weights, actual)):
        raise ValueError("input, routes, weights, and output must use one device")
    if bool(((ids < 0) | (ids >= num_experts)).any()):
        raise ValueError("route IDs must identify valid experts")
    _finite("input", x)
    _finite("output", actual)
    _finite("route weights", weights)
    if bool((weights < 0).any()):
        raise ValueError("interval propagation requires nonnegative route weights")
    _finite("BF16 route weights", weights.bfloat16())

    launch = getattr(binding, "fused_launch", None)
    expected = {
        "weight_layout": "prq2",
        "element_dtype": "bf16",
        "activation": "relu2",
        "hidden_size": hidden,
        "intermediate_size": intermediate_size,
        "num_experts": num_experts,
        "top_k": topk,
        "direct_topk_routes": False,
        "tc_decode_fused_sum": False,
        "prefill_fused_sum_fp32": False,
        "apply_router_weight_on_input": False,
    }
    for name, value in expected.items():
        if getattr(launch, name, None) != value:
            raise ValueError(f"packed PRQ2 prefill requires launch.{name}={value!r}")
    if (
        getattr(binding, "route_expert_map", None) is not None
        or getattr(binding, "output_expert_map", None) is not None
    ):
        raise ValueError("this validator requires unmapped expert IDs")
    routing = check_packed_routes(binding, ids, num_experts)

    stages = []
    for name, width in (
        ("intermediate_cache2", intermediate_size),
        ("intermediate_cache13", hidden),
    ):
        value = getattr(binding, name, None)
        if (
            not isinstance(value, torch.Tensor)
            or value.dtype != torch.bfloat16
            or value.device != x.device
            or not value.is_contiguous()
            or value.numel() < m * topk * width
        ):
            raise ValueError(f"{name} does not contain the required BF16 stage")
        stages.append(value.view(-1)[: m * topk * width].view(m, topk, width))
    activations, contributions = stages
    _finite("FC1 activations", activations)
    _finite("FC2 weighted contributions", contributions)
    total = torch.zeros_like(actual, dtype=torch.float32)
    for slot in range(topk):
        total.add_(contributions[:, slot].float())
    reconstructed = total.bfloat16()
    if not torch.equal(reconstructed.view(torch.int16), actual.view(torch.int16)):
        raise AssertionError("final output differs from the exact slot-order sum")

    max_fc1_width = max_fc2_width = 0.0
    experts_checked = 0
    for expert in range(num_experts):
        rows, slots = (ids == expert).nonzero(as_tuple=True)
        if rows.numel() == 0:
            continue
        up, down = decode(expert)
        if up.shape != (intermediate_size, hidden) or down.shape != (
            hidden,
            intermediate_size,
        ):
            raise ValueError(f"expert {expert}: decoded projection shapes differ")
        lower, upper = projection_interval(x[rows], up)
        lower = lower.bfloat16().float().relu().square().bfloat16()
        upper = upper.bfloat16().float().relu().square().bfloat16()
        incoming = activations[rows, slots]
        max_fc1_width = max(
            max_fc1_width,
            _check_interval(f"expert {expert} FC1 activation", incoming, lower, upper),
        )
        lower, upper = projection_interval(incoming, down)
        route_weight = weights[rows, slots, None].bfloat16().float()
        lower = (lower.bfloat16().float() * route_weight).bfloat16()
        upper = (upper.bfloat16().float() * route_weight).bfloat16()
        max_fc2_width = max(
            max_fc2_width,
            _check_interval(
                f"expert {expert} FC2 weighted contribution",
                contributions[rows, slots],
                lower,
                upper,
            ),
        )
        experts_checked += 1
    return {
        "passed": True,
        "budget": "K*2**-23/(1-K*2**-23)*sumabs",
        "budget_is_isa_guarantee": False,
        "routing": routing,
        "final_sum_bitwise_exact": True,
        "experts_checked": experts_checked,
        "fc1_elements_checked": m * topk * intermediate_size,
        "fc2_elements_checked": m * topk * hidden,
        "fc1_max_interval_width": max_fc1_width,
        "fc2_max_interval_width": max_fc2_width,
        "limits": (
            "Combined FC1/activation and FC2/weighting checks. "
            "No internal-accumulator or universal subnormal guarantee. "
            "Cache equality and global reference metrics are caller checks."
        ),
    }


@torch.inference_mode()
def expand_prq2_projection(
    seeds: torch.Tensor, scales: torch.Tensor, *, codec: str = "p2"
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build equivalent NVFP4 payload and swizzled G16 scales for tests only.

    Fold each signed scale into the payload. Repeat its magnitude once per K16
    block of its group (eight times for G128; G64/G32/G16 scales of P2_B32/B16
    are detected from the scale shape). Runtime PRQ2 kernels must retain their
    original compact tensors.
    ``codec="p1"`` expands PRQ1 seeds uint16 [E,N,K/16] (prq_codec.P1);
    ``codec="p3"`` expands packed PRQ3 seeds int32 [E,N,3K/32] (prq_codec.P3).
    Seeds may also be the uint8 seed bytes of the B12X entry points.
    """
    if seeds.dtype == torch.uint8:
        seeds = seeds.clone(memory_format=torch.contiguous_format)  # aligned, dense
        seeds = seeds.view(torch.int32 if codec == "p3" else torch.uint16)
    if codec == "p3":
        if seeds.dtype != torch.int32 or seeds.ndim != 3:
            raise ValueError("PRQ p3 seeds must be int32 [E,N,3K/32]")
        e, n, cols = seeds.shape
        k = cols * 32 // 3
    else:
        vps = 16 if codec == "p1" else 8
        if seeds.dtype != torch.uint16 or seeds.ndim != 3:
            raise ValueError(f"PRQ seeds must be uint16 [E,N,K/{vps}]")
        e, n, k8 = seeds.shape
        k = k8 * vps
    if n % 128 or k % 128:
        raise ValueError("PRQ2 control requires N/K divisible by 128")
    if (
        scales.dtype != torch.float8_e4m3fn
        or scales.ndim != 3
        or scales.shape[:2] != (e, n)
        or scales.shape[2] not in tuple(k // g for g in (128, 64, 32, 16))
    ):
        raise ValueError("PRQ2 control requires signed E4M3 G128/G64/G32/G16 scales")
    group = k // scales.shape[2]
    if scales.device != seeds.device or not bool(torch.isfinite(scales.float()).all()):
        raise ValueError("PRQ2 control requires finite scales on the seed device")
    if e > 1 and 4 * e * n * k > 1 << 30:  # bound the int64 temporaries per call
        parts = [
            expand_prq2_projection(seeds[j : j + 1], scales[j : j + 1], codec=codec)
            for j in range(e)
        ]
        return tuple(torch.cat(t) for t in zip(*parts))
    if codec in ("p1", "p3"):
        from b12x._lib.prq_codec import P3, expand_words, p1_active

        # [E,N,K/8] words, 32-bit kernel math
        words = expand_words(p1_active() if codec == "p1" else P3, seeds)
    else:
        words = (seeds.long() * 1664525 + 1013904223) & 0xFFFFFFFF
    scale_bytes = scales.view(torch.uint8)
    signs = (scale_bytes.long() >> 7).repeat_interleave(group // 8, dim=-1)
    words = words ^ (signs * 0x88888888)
    shifts = torch.arange(4, device=seeds.device) * 8
    payload = ((words[..., None] >> shifts) & 255).to(torch.uint8).flatten(-2)
    magnitude = (scale_bytes & 127).repeat_interleave(group // 16, dim=-1)
    swizzled = (
        magnitude.reshape(e, n // 128, 4, 32, k // 64, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .contiguous()
        .reshape(e, -1)
    )
    return payload, swizzled


@torch.inference_mode()
def check_a4_equivalence(actual, reference, *, absolute_bound):
    """Check the existing NVFP4 BF16 bound and full-layer aggregate limits.

    The caller supplies the existing NVFP4 amplitude/rounding bound. Atomic
    BF16 reduction can change addition order across otherwise identical calls.
    These limits compare the same quantized computation, not unquantized BF16.
    """
    if actual.shape != reference.shape:
        raise ValueError("A4 output shapes differ")
    _finite("A4 output", actual)
    _finite("NVFP4 control", reference)
    left, right = actual.float(), reference.float()
    delta = left - right
    max_abs = float(delta.abs().max())
    relative_l2 = float(delta.norm() / right.norm().clamp_min(1e-10))
    cosine = (
        float(
            torch.nn.functional.cosine_similarity(
                left.flatten(), right.flatten(), dim=0
            )
        )
        if bool(right.any())
        else float(not bool(left.any()))
    )
    metrics = {
        "max_abs": max_abs,
        "absolute_bound": absolute_bound,
        "relative_l2": relative_l2,
        "cosine": cosine,
    }
    print(f"A4 equivalence: {metrics}")
    if max_abs > absolute_bound:
        raise AssertionError(f"A4 NVFP4 BF16 bound failed: {metrics}")
    if relative_l2 > 0.01 or cosine < 0.999:
        raise AssertionError(f"A4 aggregate error: {metrics}; limits=0.01/0.999")
    return metrics


@torch.inference_mode()
def check_a4_dynamic_routes(binding, x, ids, weights, *, num_experts, tile_m):
    """Check live grouped A4 routes and weights exactly after eager or replay."""
    if (
        binding.a.data_ptr() != x.data_ptr()
        or binding.topk_ids.data_ptr() != ids.data_ptr()
        or binding.topk_weights.data_ptr() != weights.data_ptr()
    ):
        raise AssertionError("A4 live input pointers differ")
    ids_cpu, weights_cpu = ids.cpu().long(), weights.cpu()
    counts = torch.bincount(ids_cpu.flatten(), minlength=num_experts)
    actual_counts = binding.row_counts.cpu().long()[:num_experts]
    if not torch.equal(actual_counts, counts):
        raise AssertionError("A4 live expert counts differ")
    expected_base = torch.cat(
        (torch.zeros(1, dtype=torch.long), ((counts + tile_m - 1) // tile_m).cumsum(0))
    )
    actual_base = binding.expert_tile_base.cpu().long()[: num_experts + 1]
    if not torch.equal(actual_base, expected_base):
        raise AssertionError("A4 live expert tile bases differ")
    token_map, token_weights = (
        binding.token_map.cpu().long(),
        binding.token_weights.cpu(),
    )
    for expert in range(num_experts):
        rows, slots = (ids_cpu == expert).nonzero(as_tuple=True)
        if rows.unique().numel() != rows.numel():
            raise ValueError("this route check requires distinct experts per token")
        start, count = int(actual_base[expert]) * tile_m, rows.numel()
        expected_map = (
            rows * ids.shape[1] + slots if binding.deterministic_output else rows
        )
        expected_map, expected_order = expected_map.sort()
        live_rows, order = token_map[start : start + count].sort()
        if not torch.equal(live_rows, expected_map):
            raise AssertionError(f"expert {expert}: A4 live route membership differs")
        if not torch.equal(
            token_weights[start : start + count][order],
            weights_cpu[rows, slots][expected_order],
        ):
            raise AssertionError(f"expert {expert}: A4 live route weights differ")


@pytest.fixture
def ieee_fp32_matmul():
    """IEEE FP32 matmuls (no TF32, no reduced-precision BF16 reductions) for one
    test. cuBLAS flags are not plain attributes, so they are restored by hand
    instead of through monkeypatch."""
    matmul = torch.backends.cuda.matmul
    previous = matmul.fp32_precision
    bf16 = getattr(matmul, "allow_bf16_reduced_precision_reduction", None)
    matmul.fp32_precision = "ieee"
    if bf16 is not None:  # older PyTorch only
        matmul.allow_bf16_reduced_precision_reduction = False
    try:
        yield
    finally:
        matmul.fp32_precision = previous
        if bf16 is not None:
            matmul.allow_bf16_reduced_precision_reduction = bf16


@pytest.fixture(autouse=True)
def drop_cached_expert_views():
    """Autouse wherever imported: after each test, drop the fused-MoE weight-view
    cache, which keeps every expert weight set of earlier cases alive (tens of GB
    across the large PRQ files). Compiled kernels stay cached."""
    yield
    import sys

    impl = sys.modules.get("b12x.moe.fused_moe._impl")  # loaded only if a case ran
    if impl is not None:
        impl._WEIGHT_CACHE.clear()


def a4_control_metrics(actual, control, *, absolute_bound):
    """Report-only comparison with the expanded-NVFP4 control: max_abs against the
    NVFP4 BF16 bound, relative L2 and cosine. Nothing is asserted here; callers
    assert against their FP32 A4 reference."""
    left, right = actual.float(), control.float()
    delta = left - right
    return {
        "max_abs": float(delta.abs().max()),
        "absolute_bound": float(absolute_bound),
        "relative_l2": float(delta.norm() / right.norm().clamp_min(1e-30)),
        "cosine": float(
            torch.nn.functional.cosine_similarity(
                left.flatten(), right.flatten(), dim=0
            )
        ),
    }
