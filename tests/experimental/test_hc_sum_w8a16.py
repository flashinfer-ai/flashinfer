# SPDX-License-Identifier: Apache-2.0
"""Quantized HC arithmetic, ownership and graph contracts on SM100/SM103."""

from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

from flashinfer.hyperconnection import (
    HCSumRuntime,
    HCSumState,
    prepare_hc_sum_w8a16_weights,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="requires SM100 or SM103",
)


def weights(h, lowrank, seed=42):
    gen = torch.Generator().manual_seed(seed)
    return [
        (torch.randn(shape, generator=gen) * scale).bfloat16()
        for shape, scale in [
            ((lowrank, 4 * h), h**-0.5),
            ((4 * h, lowrank), 2 * lowrank**-0.5),
            ((4, 4 * h), h**-0.5),
            ((4, h), 0.15),
        ]
    ]


def reference(r, sums, plan, *, intermediates=False):
    """FP64 arithmetic on the quantized mathematical weights, with HC casts."""
    t, h, lowrank = r.shape[0], plan.hidden_size, plan.lowrank
    qdown = plan.packed_down.view(
        torch.float8_e4m3fn
    ).double() * plan.down_scale.double().unsqueeze(-1)
    qup = plan.up[..., :lowrank].view(
        torch.float8_e4m3fn
    ).double() * plan.up_scale.double().unsqueeze(-1)
    x = r.double().reshape(t, 4, h)
    inv = torch.rsqrt(sums.double() / h + plan.rms_eps)
    partials = torch.stack([x[:, c] @ qdown[c, : lowrank + 4].T for c in range(4)])
    raw = sum(partials[c] * inv[:, c : c + 1] for c in range(4))
    raw_fp64 = raw
    if t > plan._small_rows():
        raw = raw.bfloat16().double()
    down = F.silu(raw[:, :lowrank] * 0.25).bfloat16().double()
    alpha = (2 * torch.sigmoid(raw[:, lowrank:] * 0.25)).float()
    normed = (x * inv[:, :, None] * (1 + plan.norm.T.double())).bfloat16().double()
    logits = (down @ qup.reshape(4 * h, lowrank).T).reshape(t, 4, h)
    if t <= plan._small_rows():
        mixed = (torch.sigmoid(logits) * normed).mean(1)
    else:
        gate = torch.sigmoid(logits.bfloat16().double()).bfloat16().double()
        mixed = (gate * normed).bfloat16().double().mean(1)
    if intermediates:
        return mixed.bfloat16(), alpha, raw_fp64, partials
    return mixed.bfloat16(), alpha


def check_alpha(actual, expected, raw_fp64, lowrank, small_rows=24):
    if actual.shape[0] <= small_rows:
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
        return
    # FP32 accumulation can straddle a BF16 midpoint before the large path's
    # raw-logit cast (also covered by the BF16 HC suite's alpha contract).
    # Bound projection error at 2e-5, then round the interval's endpoints.
    # Away from a midpoint this retains the original strict alpha check.
    raw = raw_fp64[:, lowrank:]
    error = 2e-5 + 2e-5 * raw.abs()
    lower = 2 * torch.sigmoid((raw - error).bfloat16().double() * 0.25)
    upper = 2 * torch.sigmoid((raw + error).bfloat16().double() * 0.25)
    value = actual.double()
    torch.testing.assert_close(
        value, value.clamp(min=lower, max=upper), rtol=2e-5, atol=2e-5
    )


@pytest.mark.parametrize(
    "h,lowrank,rows",
    [(512, 64, t) for t in (*range(25), 25, 64, 129)]
    + [
        (1536, 192, 3),
        (1536, 192, 25),
        (2560, 320, 1),
        (2560, 320, 24),
        (2560, 320, 25),
        (512, 64, 32),
        (512, 64, 33),
        (2560, 320, 64),
        (2560, 320, 65),
        (2560, 320, 80),
        (2560, 320, 81),
        (4096, 320, 64),
        (4096, 320, 65),
        (6144, 192, 48),
        (6144, 192, 49),
        (6144, 64, 49),
        (6144, 64, 64),
        (512, 448, 64),
        (512, 576, 64),
        (2560, 320, 256),
        (2560, 320, 1024),
        (2560, 320, 2048),
        (16384, 64, 1),
        (16384, 64, 25),
        (1536, 192, 129),
        (512, 2112, 25),
    ],
)
def test_quantized_reference_and_apply(h, lowrank, rows):
    plan = prepare_hc_sum_w8a16_weights(*weights(h, lowrank), device="cuda")
    torch.manual_seed(73)
    r = torch.randn(rows, 4 * h, device="cuda", dtype=torch.bfloat16)
    core = torch.randn(rows, h, device="cuda", dtype=torch.bfloat16)
    sums = plan.bootstrap(r)
    ws = plan.allocate_workspace(rows)
    expected, expected_alpha, raw_fp64, partials = reference(
        r, sums, plan, intermediates=True
    )
    ws.sum_sq.fill_(float("nan"))
    ws.down.fill_(float("nan"))
    mixed, alpha = plan.mix(r, sums, ws)
    assert torch.isfinite(ws.down).all()
    down_raw = raw_fp64.bfloat16().double() if rows > plan._small_rows() else raw_fp64
    expected_down = F.silu(down_raw[:, :lowrank] * 0.25).bfloat16()
    torch.testing.assert_close(ws.down, expected_down, rtol=0.008, atol=0.004)
    torch.testing.assert_close(mixed, expected, rtol=0.02, atol=0.004)
    if rows > plan._small_rows():
        torch.testing.assert_close(
            ws.partial.double()
            .reshape(4, -1, rows, plan.packed_down.shape[1])
            .sum(1)[:, :, : lowrank + 4],
            partials,
            rtol=2e-5,
            atol=2e-5,
        )
    check_alpha(alpha, expected_alpha, raw_fp64, lowrank, plan._small_rows())
    assert torch.count_nonzero(ws.sum_sq).item() == 0
    actual, next_sums = plan.apply(core, r, ws)
    full = r.double().view(rows, 4, h) + alpha.double().unsqueeze(
        -1
    ) * core.double().unsqueeze(1)
    torch.testing.assert_close(
        actual, full.reshape(rows, 4 * h).bfloat16(), rtol=0.008, atol=0.008
    )
    torch.testing.assert_close(
        next_sums, full.square().sum(-1).float(), rtol=2e-5, atol=1e-3
    )


@pytest.mark.parametrize("rows", [100, 200])
@pytest.mark.parametrize("lowrank", [64, 192])
def test_premma_partial_token_tiles(rows, lowrank):
    test_quantized_reference_and_apply(512, lowrank, rows)


@pytest.mark.parametrize("rows", [1, 9, 17, 24])
@pytest.mark.parametrize(
    "variant", ["down_narrow_split2", "down_wide", "down_unsplit", "up_wide"]
)
def test_native_mma_structural_variants(rows, variant):
    sms = torch.cuda.get_device_properties(
        torch.cuda.current_device()
    ).multi_processor_count
    h, lowrank = 512, 64
    if variant == "up_wide":
        h = max(512, ((32 * sms + 511) // 512) * 512)
        assert h <= 16384
    elif variant == "down_narrow_split2":
        lowrank = max(0, (8 * sms - 67 + 127) // 128) * 128 + 64
    else:
        target = (16 if variant == "down_wide" else 32) * sms
        lowrank = ((target + 127) // 128) * 128 + 64
    if variant == "up_wide":
        assert h // 16 >= 2 * sms
    else:
        wide = (lowrank + 4 + 15) // 16 >= sms
        width = 16 if wide else 8
        tiles = (lowrank + 4 + width - 1) // width
        splits = 4 if tiles <= sms else 2 if tiles <= 2 * sms else 1
        expected = {
            "down_narrow_split2": (False, 2),
            "down_wide": (True, 2),
            "down_unsplit": (True, 1),
        }[variant]
        assert (wide, splits) == expected
    test_quantized_reference_and_apply(h, lowrank, rows)


@pytest.mark.parametrize("rows", [1, 8, 24])
def test_small_mma_preserves_bf16_activation_range(rows):
    plan = prepare_hc_sum_w8a16_weights(*weights(512, 64), device="cuda")
    torch.manual_seed(615)
    residual = torch.randn(rows, 2048, device="cuda", dtype=torch.bfloat16) * 2**18
    assert residual.abs().max() > torch.finfo(torch.float16).max
    sums = plan.bootstrap(residual)
    workspace = plan.allocate_workspace(rows)
    expected, alpha, raw, _ = reference(residual, sums, plan, intermediates=True)
    actual, actual_alpha = plan.mix(residual, sums, workspace)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.004)
    check_alpha(actual_alpha, alpha, raw, 64)


@pytest.mark.parametrize("h", [512, 2560])
@pytest.mark.parametrize("lowrank", [64, 192, 320, 448, 576])
def test_smem_up_matches_register_kernel(h, lowrank):
    """Shared-memory Up is bit-identical to the register kernel.

    L <= 448 runs the staged kernel (kW = 1 for T <= 8, kW = 2 with staged
    epilogue operands above); L = 576 exercises the fallback.
    """
    from flashinfer.experimental.hc_sum_sm100.weight_only import _module

    plan = prepare_hc_sum_w8a16_weights(*weights(h, lowrank), device="cuda")
    module = _module(h)
    gen = torch.Generator(device="cuda").manual_seed(511)
    for rows in (1, 7, 8, 9, 16, 17, 24):
        residual = torch.randn(
            rows, 4 * h, device="cuda", dtype=torch.bfloat16, generator=gen
        )
        sums = plan.bootstrap(residual)
        down = (
            torch.randn(
                rows, lowrank, device="cuda", dtype=torch.float32, generator=gen
            )
            * 0.5
        ).bfloat16()
        outputs = []
        for up in (module.up, module.up_legacy):
            mixed = torch.full((rows, h), float("nan"), device="cuda").bfloat16()
            next_sums = torch.full((rows, 4), float("nan"), device="cuda")
            up(
                down,
                plan.up,
                plan.up_scale,
                residual,
                plan.norm,
                sums,
                mixed,
                next_sums,
                lowrank,
                plan.rms_eps,
            )
            assert torch.equal(next_sums, torch.zeros_like(next_sums))
            outputs.append(mixed)
        assert torch.isfinite(outputs[0]).all()
        assert torch.equal(outputs[0], outputs[1]), (rows, lowrank)


@pytest.mark.parametrize(
    "h,lowrank",
    [(512, 64), (2560, 320), (4096, 448), (8192, 64), (11264, 192), (12288, 64)],
)
def test_default_down_matches_reference(h, lowrank):
    """Default small-T Down (16-CTA cluster, every token tile in one CTA).

    Both it and the register ring kernel match the FP64 reference; H above the
    cluster kernel's register limit (kMaxHidden = 11264 in
    csrc/weight_only_down_nt.cuh) falls back to the ring kernel bit for bit.
    """
    from flashinfer.experimental.hc_sum_sm100.weight_only import _module

    plan = prepare_hc_sum_w8a16_weights(*weights(h, lowrank), device="cuda")
    module = _module(h)
    torch.manual_seed(271)
    for rows in (1, 7, 8, 9, 16, 17, 24):
        residual = torch.randn(rows, 4 * h, device="cuda", dtype=torch.bfloat16)
        sums = plan.bootstrap(residual)
        _, alpha, raw, _ = reference(residual, sums, plan, intermediates=True)
        expected_down = F.silu(raw[:, :lowrank] * 0.25).bfloat16()
        outputs = []
        for down in (module.down, module.down_legacy):
            z = torch.full((rows, lowrank), float("nan"), device="cuda").bfloat16()
            a = torch.full((rows, 4), float("nan"), device="cuda")
            down(
                residual,
                sums,
                plan.packed_down,
                plan.down_scale,
                z,
                a,
                lowrank,
                plan.rms_eps,
            )
            torch.testing.assert_close(z, expected_down, rtol=0.008, atol=0.004)
            check_alpha(a, alpha, raw, lowrank)
            outputs.append((z, a))
        if h > 11264:
            assert torch.equal(outputs[0][0], outputs[1][0])
            assert torch.equal(outputs[0][1], outputs[1][1])


@pytest.mark.parametrize("rows", [17, 80])
@pytest.mark.parametrize("use_graph", [False, True])
def test_down_falls_back_on_green_context_stream(rows, use_graph):
    pytest.importorskip("cuda.bindings.driver")
    from flashinfer.experimental.hc_sum_sm100.weight_only import _module
    from flashinfer.green_ctx import split_device_green_ctx

    device = torch.device("cuda", torch.cuda.current_device())
    streams, resources = split_device_green_ctx(device, num_groups=1, min_count=8)
    if resources[0].sm.smCount >= 16:
        pytest.skip("requires a green context with fewer than 16 SMs")
    stream = streams[0]
    h, lowrank = 512, 64
    plan = prepare_hc_sum_w8a16_weights(*weights(h, lowrank), device=device)
    module = _module(h)
    residual = torch.randn(rows, 4 * h, device=device, dtype=torch.bfloat16)
    sums = plan.bootstrap(residual)
    actual, expected = (plan.allocate_workspace(rows) for _ in range(2))

    def run(down, workspace):
        down(
            residual,
            sums,
            plan.packed_down,
            plan.down_scale,
            workspace.down,
            workspace.alpha,
            lowrank,
            plan.rms_eps,
        )

    run(module.down, actual)
    run(module.down_legacy, expected)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        actual.down.fill_(float("nan"))
        actual.alpha.fill_(float("nan"))
        run(module.down, actual)
        if use_graph:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                run(module.down, actual)
            actual.down.fill_(float("nan"))
            actual.alpha.fill_(float("nan"))
            graph.replay()
    stream.synchronize()
    torch.testing.assert_close(actual.down, expected.down, rtol=0, atol=0)
    torch.testing.assert_close(actual.alpha, expected.alpha, rtol=0, atol=0)


@pytest.mark.parametrize("default_device", ["meta", "cuda:1"])
def test_prepare_cpu_weights_with_non_cpu_default(default_device):
    if default_device == "cuda:1" and torch.cuda.device_count() < 2:
        pytest.skip("requires two CUDA devices")
    checkpoint = weights(512, 64)
    target = torch.device("cuda:0")
    expected = prepare_hc_sum_w8a16_weights(*checkpoint, device=target)
    with torch.device(default_device):
        actual = prepare_hc_sum_w8a16_weights(*checkpoint, device=target)
    for result, reference in zip(actual._weights, expected._weights, strict=True):
        assert result.device == target
        torch.testing.assert_close(result, reference, rtol=0, atol=0)


def test_same_fp8_storage_across_small_large_boundary():
    plan = prepare_hc_sum_w8a16_weights(*weights(512, 64), device="cuda")
    pointers = tuple(x.data_ptr() for x in plan._weights)
    contents = [x.cpu().clone() for x in plan._weights]
    torch.manual_seed(927)
    for rows in (24, 25, 64, 65, 80, 81):
        residual = torch.randn(rows, 2048, device="cuda", dtype=torch.bfloat16)
        sums = plan.bootstrap(residual)
        workspace = plan.allocate_workspace(rows)
        expected, alpha, raw, _ = reference(residual, sums, plan, intermediates=True)
        actual, actual_alpha = plan.mix(residual, sums, workspace)
        torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.004)
        check_alpha(actual_alpha, alpha, raw, 64, plan._small_rows())
        assert tuple(x.data_ptr() for x in plan._weights) == pointers
        for value, before in zip(plan._weights, contents, strict=True):
            torch.testing.assert_close(value.cpu(), before, rtol=0, atol=0)


@pytest.mark.parametrize(
    "rows,lowrank,sm_count,width,splits,up_tile",
    [
        (25, 64, 4, 32, 1, (128, 32, 64)),
        (25, 64, 8, 32, 2, (128, 32, 64)),
        (32, 192, 16, 32, 2, (128, 32, 64)),
        (33, 448, 64, 64, 4, (128, 64, 64)),
        (50, 64, 16, 64, 4, (128, 64, 64)),
        (50, 64, 8, 64, 2, (128, 64, 64)),
        (128, 192, 64, 64, 4, (128, 128, 64)),
        (129, 64, 8, 128, 1, (128, 128, 64)),
        (300, 64, 16, 128, 1, (256, 192, 64)),
        (200, 64, 32, 128, 4, (128, 128, 64)),
        (300, 192, 16, 128, 1, (256, 192, 64)),
    ],
)
def test_premma_partition_and_tile_variants(
    rows, lowrank, sm_count, width, splits, up_tile
):
    # Force coverage independently of the physical GPU's SM count. Kernel grids
    # still use the real device, and every variant must match the same reference.
    plan = replace(
        prepare_hc_sum_w8a16_weights(*weights(512, lowrank), device="cuda"),
        sm_count=sm_count,
        _small_rows_limit=24,  # keep covering the large path at these T
    )
    assert plan._down_tactic(rows) == ((128, width, 128), splits)
    assert plan._up_tactic(rows) == up_tile
    torch.manual_seed(73)
    residual = torch.randn(rows, 2048, device="cuda", dtype=torch.bfloat16)
    sums = plan.bootstrap(residual)
    ws = plan.allocate_workspace(rows)
    expected, alpha, raw, partials = reference(residual, sums, plan, intermediates=True)
    ws.down.fill_(float("nan"))
    plan.mix(residual, sums, ws)
    torch.testing.assert_close(ws.mixed, expected, rtol=0.02, atol=0.004)
    torch.testing.assert_close(
        ws.partial.double().reshape(4, splits, rows, -1).sum(1)[:, :, : lowrank + 4],
        partials,
        rtol=2e-5,
        atol=2e-5,
    )
    check_alpha(ws.alpha, alpha, raw, lowrank, plan._small_rows())
    assert torch.isfinite(ws.down).all()


def test_quantization_storage_and_zero_channels():
    w = weights(512, 64)
    w[0][0].zero_()
    w[1][0].zero_()
    w[2][0].zero_()
    plan = prepare_hc_sum_w8a16_weights(*w, device="cuda")
    assert plan.packed_down.dtype == plan.up.dtype == torch.uint8
    assert plan.up.shape == (4, 512, 64)
    assert plan.norm.dtype == torch.bfloat16 and plan.down_scale.dtype == torch.float32
    assert torch.all((plan.packed_down[:, 0] & 0x7F) == 0)
    assert torch.all((plan.packed_down[:, 64] & 0x7F) == 0)
    assert torch.all((plan.up[0, 0] & 0x7F) == 0)
    assert torch.equal(plan.down_scale[:, 0], torch.ones(4, device="cuda"))
    assert plan.up_scale[0, 0].item() == 1
    folded = (
        (torch.cat((w[0], w[2])).float()) * (1 + w[3].float().flatten())
    ).bfloat16()
    reconstructed = (
        plan.packed_down[:, :68].view(torch.float8_e4m3fn).float()
        * plan.down_scale[:, :68, None]
    ).cpu()
    expected = folded.view(68, 4, 512).transpose(0, 1).float()
    assert torch.all(
        (reconstructed - expected).abs() <= plan.down_scale[:, :68, None].cpu() * 16.001
    )
    assert torch.all(plan.packed_down[:, 68:] == 0)
    reconstructed_up = (
        plan.up.view(torch.float8_e4m3fn).float() * plan.up_scale[..., None]
    ).cpu()
    expected_up = w[1].reshape(4, 512, 64).float()
    assert torch.all(
        (reconstructed_up - expected_up).abs()
        <= 16.001 * plan.up_scale[..., None].cpu()
    )


@pytest.mark.parametrize(
    "h,rows,lowrank",
    [
        (512, 3, 64),
        (512, 25, 64),
        (512, 33, 64),
        (512, 81, 64),
        (512, 8, 2112),
        (6144, 49, 64),
        (8192, 32, 192),
        (8192, 33, 448),
        (8192, 64, 448),
    ],
)
@pytest.mark.parametrize("deterministic", [False, True])
def test_runtime_graph_input_changes(h, rows, lowrank, deterministic):
    plan = prepare_hc_sum_w8a16_weights(*weights(h, lowrank), device="cuda")
    runtime = HCSumRuntime(plan, deterministic=deterministic)
    r = torch.randn(rows, 4 * h, device="cuda", dtype=torch.bfloat16)
    core = torch.randn(rows, h, device="cuda", dtype=torch.bfloat16)
    for _ in range(3):
        mixed, ctx = runtime.mix(r)
        state = ctx.apply(core)
        runtime.mix(state.residual, state)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        mixed, ctx = runtime.mix(r)
        state = ctx.apply(core)
        second, second_ctx = runtime.mix(state.residual, state)
    if lowrank == 2112:
        # Both plans share the H/token template with different runtime K.
        # Preparing/running the smaller plan must not invalidate this graph.
        other_plan = prepare_hc_sum_w8a16_weights(*weights(h, 1600), device="cuda")
        other_runtime = HCSumRuntime(other_plan)
        other_runtime.mix(r)
        torch.cuda.synchronize()
    for _ in range(2):
        r.normal_()
        core.normal_()
        state.sum_sq.fill_(float("nan"))
        ctx._workspace.down.fill_(float("nan"))
        second_ctx._workspace.down.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        expected, alpha, raw_fp64, partials = reference(
            r, plan.bootstrap(r), plan, intermediates=True
        )
        torch.testing.assert_close(mixed, expected, rtol=0.02, atol=0.004)
        assert torch.isfinite(ctx._workspace.down).all()
        assert torch.isfinite(second_ctx._workspace.down).all()
        if rows > plan._small_rows():
            torch.testing.assert_close(
                ctx._workspace.partial.double()
                .reshape(4, -1, rows, plan.packed_down.shape[1])
                .sum(1)[:, :, : lowrank + 4],
                partials,
                rtol=2e-5,
                atol=2e-5,
            )
        check_alpha(ctx.alpha, alpha, raw_fp64, lowrank, plan._small_rows())
        expected2, _ = reference(state.residual, state.sum_sq, plan)
        torch.testing.assert_close(second, expected2, rtol=0.02, atol=0.004)
        assert torch.isfinite(state.sum_sq).all()


@pytest.mark.parametrize("rows", [1, 8, 17, 25, 33, 80])
@pytest.mark.parametrize("deterministic", [False, True])
def test_consecutive_mix_graph_scratch_reuse(rows, deterministic, h=512):
    plan = prepare_hc_sum_w8a16_weights(*weights(h, 64), device="cuda")
    runtime = HCSumRuntime(plan, deterministic=deterministic)
    residuals = [torch.randn(rows, 4 * h, device="cuda").bfloat16() for _ in range(2)]
    # The first state models a carried odd-row partition on the next Mix.
    sums = torch.empty((rows + 1, 4), dtype=torch.float32, device="cuda")[1:]
    assert sums.data_ptr() % 32 == 16
    states = [
        HCSumState(residuals[0], plan.bootstrap(residuals[0], out_sum=sums)),
        HCSumState(residuals[1], plan.bootstrap(residuals[1])),
    ]
    core = torch.randn(rows, h, device="cuda", dtype=torch.bfloat16)

    def run():
        # No bootstrap or Apply may serialize the direct Up -> Down edge.
        first, ctx0 = runtime.mix(residuals[0], states[0])
        assert ctx0._mix_input_sum is sums
        second, ctx1 = runtime.mix(residuals[1], states[1])
        ctx0.apply(core)
        ctx1.apply(core)
        return first, second, ctx0.alpha, ctx1.alpha

    for _ in range(3):
        run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        first, second, alpha0, alpha1 = run()
    for _ in range(3):
        for state in states:
            state.residual.normal_()
            state.sum_sq.copy_(plan.bootstrap(state.residual))
        graph.replay()
        torch.cuda.synchronize()
        for mixed, alpha, state in zip(
            (first, second), (alpha0, alpha1), states, strict=True
        ):
            expected, expected_alpha = reference(state.residual, state.sum_sq, plan)
            torch.testing.assert_close(mixed, expected, rtol=0.02, atol=0.004)
            torch.testing.assert_close(alpha, expected_alpha, rtol=2e-5, atol=2e-5)


def test_invalid_inputs_and_workspace_aliases():
    w = weights(512, 64)
    for eps in (1e-50, 1e-40, 1e300):
        with pytest.raises(ValueError, match="FP32"):
            prepare_hc_sum_w8a16_weights(*w, device="cuda", rms_eps=eps)
    # Expanded views have the rejected logical shape without allocating GBs.
    scalar = torch.zeros(1, dtype=torch.bfloat16)
    for large_l in (2**31 + 64, 2**32 + 64):
        with pytest.raises(ValueError, match="less than"):
            prepare_hc_sum_w8a16_weights(
                scalar.expand(large_l, 2048),
                scalar.expand(2048, large_l),
                scalar.expand(4, 2048),
                scalar.expand(4, 512),
                device="cuda",
            )
    with pytest.raises(ValueError, match="BF16"):
        prepare_hc_sum_w8a16_weights(w[0].half(), *w[1:], device="cuda")
    bad = [x.clone() for x in w]
    bad[1][0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        prepare_hc_sum_w8a16_weights(*bad, device="cuda")
    plan = prepare_hc_sum_w8a16_weights(*w, device="cuda")
    r = torch.randn(1, 2048, device="cuda", dtype=torch.bfloat16)
    sums = plan.bootstrap(r)
    ws = plan.allocate_workspace(1)
    with pytest.raises(ValueError, match="aliases"):
        plan.mix(r, sums, replace(ws, mixed=plan.norm.reshape(-1)[:512].view(1, 512)))
    with pytest.raises(ValueError, match="another plan"):
        plan.mix(r, sums, replace(ws, plan=None))
    with pytest.raises(ValueError, match="residual"):
        plan.mix(r.half(), sums, ws)


@pytest.mark.parametrize("rows", [25, 49, 80])
def test_expanded_small_path_register_fallback_graph(rows, monkeypatch):
    from types import SimpleNamespace

    from flashinfer.experimental.hc_sum_sm100 import weight_only

    h, lowrank = 512, 64
    plan = prepare_hc_sum_w8a16_weights(*weights(h, lowrank), device="cuda")
    module = weight_only._module(h)
    # Exercise the exact fallback launcher without requiring a partitioned GPU.
    monkeypatch.setattr(
        weight_only,
        "_module",
        lambda _: SimpleNamespace(down=module.down_legacy, up=module.up),
    )
    residual = torch.randn(rows, 4 * h, device="cuda", dtype=torch.bfloat16)
    sums = plan.bootstrap(residual)
    ws = plan.allocate_workspace(rows)
    for _ in range(3):
        plan.mix(residual, sums, ws)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        plan.mix(residual, sums, ws)
    for _ in range(2):
        residual.normal_()
        plan.bootstrap(residual, out_sum=sums)
        ws.down.fill_(float("nan"))
        ws.alpha.fill_(float("nan"))
        ws.sum_sq.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        expected, alpha, raw, _ = reference(residual, sums, plan, intermediates=True)
        torch.testing.assert_close(ws.mixed, expected, rtol=0.02, atol=0.004)
        check_alpha(ws.alpha, alpha, raw, lowrank, plan._small_rows())
        assert torch.isfinite(ws.down).all()
        assert torch.count_nonzero(ws.sum_sq) == 0


@pytest.mark.parametrize("rows", [17, 80])
def test_default_kernels_padded_outputs_and_vector_alignment(rows):
    from flashinfer.experimental.hc_sum_sm100.weight_only import _module

    h, lowrank, sentinel = 512, 64, 31.0
    plan = prepare_hc_sum_w8a16_weights(*weights(h, lowrank), device="cuda")
    module = _module(h)
    # Exercise the native 16-byte ABI without assuming Python's 32-byte guard.
    raw = torch.randn(rows * 4 * h + 16, device="cuda", dtype=torch.bfloat16)
    residual = raw[8:-8].view(rows, 4 * h)
    assert residual.data_ptr() % 32 == 16
    sums = residual.float().view(rows, 4, h).square().sum(-1)
    down = torch.full((rows, lowrank + 16), sentinel, device="cuda").bfloat16()
    alpha_storage = torch.full((rows * 4 + 8,), sentinel, device="cuda")
    alpha = alpha_storage[4:-4].view(rows, 4)
    mixed_storage = torch.full((rows * h + 16,), sentinel, device="cuda").bfloat16()
    mixed = mixed_storage[8:-8].view(rows, h)
    next_storage = torch.full((rows * 4 + 8,), sentinel, device="cuda")
    next_sums = next_storage[4:-4].view(rows, 4)
    module.down(
        residual,
        sums,
        plan.packed_down,
        plan.down_scale,
        down,
        alpha,
        lowrank,
        plan.rms_eps,
    )
    module.up(
        down,
        plan.up,
        plan.up_scale,
        residual,
        plan.norm,
        sums,
        mixed,
        next_sums,
        lowrank,
        plan.rms_eps,
    )
    expected, expected_alpha, raw_fp64, _ = reference(
        residual, sums, plan, intermediates=True
    )
    torch.testing.assert_close(mixed, expected, rtol=0.02, atol=0.004)
    check_alpha(alpha, expected_alpha, raw_fp64, lowrank, plan._small_rows())
    assert torch.all(down[:, lowrank:] == sentinel)
    for storage, guard in ((alpha_storage, 4), (mixed_storage, 8), (next_storage, 4)):
        assert torch.all(storage[:guard] == sentinel)
        assert torch.all(storage[-guard:] == sentinel)
    assert torch.count_nonzero(next_sums) == 0
