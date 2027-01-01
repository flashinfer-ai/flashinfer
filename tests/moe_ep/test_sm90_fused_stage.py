# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""The fused SM90 staging kernel writes the bytes of the Torch staging path."""

import warnings

import pytest
import torch

pytestmark = [pytest.mark.gpu, pytest.mark.arch_hopper]

_POISON = 0xA5


class _Stager:
    """``stage_mega_moe_inputs`` with a count of fused launches per call."""

    def __init__(self, monkeypatch):
        from flashinfer.moe_ep.backends.mega.kernel.sm90.fp8_mxfp4_bf16_pull_cutedsl import (
            fused_stage,
            staging,
        )

        self.module, self.staging, self.monkeypatch = fused_stage, staging, monkeypatch
        self.launched = 0
        real = fused_stage.fused_stage

        def counting(*args, **kwargs):
            taken = real(*args, **kwargs)
            self.launched += taken
            return taken

        monkeypatch.setattr(fused_stage, "fused_stage", counting)

    def __call__(
        self, inputs, workspace, kperm=0, fused=True, expert_range=None
    ) -> int:
        if fused:  # the default: the variable is unset
            self.monkeypatch.delenv("FLASHINFER_MEGA_FUSED_STAGE", raising=False)
        else:
            self.monkeypatch.setenv("FLASHINFER_MEGA_FUSED_STAGE", "0")
        self.launched = 0
        self.staging.stage_mega_moe_inputs(
            *inputs,
            *workspace,
            quantize_input=True,
            safe_quantization=True,
            payload_kperm=kperm,
            expert_range=expert_range,
        )
        return self.launched


@pytest.fixture
def stage(monkeypatch):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires Hopper")
    return _Stager(monkeypatch)


def _poisoned_planes(capacity, hidden, top_k):
    """Poisoned planes, so a store outside the staging contract is visible."""
    x_fp8 = torch.full((capacity, hidden), _POISON, dtype=torch.uint8, device="cuda")
    return (
        x_fp8.view(torch.float8_e4m3fn),
        torch.full((capacity, 4), float("nan"), device="cuda"),
        torch.full((capacity, top_k), -7, dtype=torch.int64, device="cuda"),
        torch.full((capacity, top_k), -3.0, device="cuda"),
    )


def _inputs(rows, hidden, top_k, scale=None, seed=0):
    """BF16 rows of mixed magnitude classes, or all scaled by ``scale``."""
    generator = torch.Generator().manual_seed(seed + rows)
    x = torch.randn(rows, hidden, generator=generator)
    kind = torch.arange(rows) % 7
    ids = torch.randint(0, 64, (rows, top_k), generator=generator)
    if scale is None:
        x[kind == 1] = 0.0
        x[kind == 2] *= 1e-35  # below the scale clamp: the tiny-row branch
        x[kind == 3] *= 1e35  # scale above the reciprocal range
        x[kind == 4] *= 1e-39  # BF16 subnormals
        ids[kind == 5] = -1  # padding rows inside the live batch
        x[kind == 6, 0], x[kind == 6, 1] = float("inf"), -float("inf")
    else:
        x *= scale
    x[:, 3::5] = torch.where(x[:, 3::5] < 0, -0.0, x[:, 3::5])
    weights = torch.rand(rows, top_k, generator=generator)
    return x.to(torch.bfloat16).cuda(), weights.cuda(), ids.cuda()


def _assert_same_bytes(workspace, reference):
    for name, got, want in zip(
        ("x", "x_sf", "ids", "weights"), workspace, reference, strict=True
    ):
        assert torch.equal(got.view(torch.uint8), want.view(torch.uint8)), name


@pytest.mark.parametrize(
    "hidden,top_k,kperm",
    [
        (2560, 10, 0),
        (2560, 10, 32),
        (2560, 10, 64),
        (128, 4, 64),
        (256, 8, 0),
        (1280, 8, 32),
        (96, 4, 32),  # 24 quads: lanes 24-31 of the first warp are idle
        (1024, 8, 64),  # whole 256-quad turns only, no partial turn
    ],
)
@pytest.mark.parametrize("rows", [0, 1, 2, 48, 300])
def test_fused_stage_matches_torch_bytes(stage, hidden, top_k, kperm, rows):
    from flashinfer.moe_ep.backends.mega.kernel.sm90.fp8_nvfp4_bf16_pull_cutedsl.weights import (
        nvfp4_kperm,
    )

    capacity = 301
    inputs = _inputs(rows, hidden, top_k)
    reference = _poisoned_planes(capacity, hidden, top_k)
    assert stage(inputs, reference, kperm, fused=False) == 0
    workspace = _poisoned_planes(capacity, hidden, top_k)
    assert stage(inputs, workspace, kperm) == (rows > 0)
    _assert_same_bytes(workspace, reference)
    assert stage.staging.staged_tokens(workspace[2]) == rows
    # Live rows and the whole id tail are written, nothing else.
    assert bool((workspace[2][rows:] == -1).all())
    assert bool((workspace[0][rows:].view(torch.uint8) == _POISON).all())
    assert bool(workspace[1][rows:].isnan().all())
    assert bool((workspace[3][rows:] == -3.0).all())
    if kperm:  # the K order of the weight preparation, on the Torch bytes
        natural = _poisoned_planes(capacity, hidden, top_k)
        assert stage(inputs, natural, fused=False) == 0
        assert torch.equal(
            workspace[0][:rows].view(torch.uint8),
            nvfp4_kperm(natural[0][:rows].view(torch.uint8), 1, kperm),
        )


@pytest.mark.parametrize("expert_range", [(0, 16), (16, 32), (48, 64), (60, 61)])
@pytest.mark.parametrize("rows", [0, 1, 48, 300])
def test_fused_stage_expert_range(stage, expert_range, rows):
    """Rank-local staging: ids inside the range become local, the rest -1;
    the payload and scale bytes are those of global staging."""
    hidden, top_k, capacity = 1024, 8, 301
    inputs = _inputs(rows, hidden, top_k)
    reference = _poisoned_planes(capacity, hidden, top_k)
    assert stage(inputs, reference, fused=False, expert_range=expert_range) == 0
    workspace = _poisoned_planes(capacity, hidden, top_k)
    assert stage(inputs, workspace, expert_range=expert_range) == (rows > 0)
    _assert_same_bytes(workspace, reference)
    begin, end = expert_range
    ids = inputs[2]
    local = (ids >= begin) & (ids < end)
    expected = torch.where(local, ids - begin, torch.full_like(ids, -1))
    assert torch.equal(workspace[2][:rows], expected)
    assert bool((workspace[2][rows:] == -1).all())
    plain = _poisoned_planes(capacity, hidden, top_k)
    assert stage(inputs, plain) == (rows > 0)
    for got, want in zip(workspace[:2], plain[:2], strict=True):
        assert torch.equal(got.view(torch.uint8), want.view(torch.uint8))
    assert torch.equal(workspace[3], plain[3])


@pytest.mark.parametrize("scale", [1e-35, 1e35])
@pytest.mark.parametrize("kperm", [0, 64])
def test_fused_stage_extreme_rows(stage, scale, kperm):
    hidden, top_k, rows = 2560, 10, 5
    inputs = _inputs(rows, hidden, top_k, scale=scale)
    reference = _poisoned_planes(rows, hidden, top_k)
    stage(inputs, reference, kperm, fused=False)
    workspace = _poisoned_planes(rows, hidden, top_k)
    assert stage(inputs, workspace, kperm) == 1
    _assert_same_bytes(workspace, reference)
    assert bool((workspace[1].isfinite() & (workspace[1] > 0)).all())
    # The row maximum maps to +-448 (0x7E / 0xFE), wherever it is stored.
    assert bool(((workspace[0].view(torch.uint8) & 0x7F) == 0x7E).any(dim=1).all())


def test_fused_stage_cuda_graph_two_batch_sizes(stage):
    hidden, top_k, capacity, kperm = 2560, 10, 64, 64
    workspace = _poisoned_planes(capacity, hidden, top_k)
    reference = _poisoned_planes(capacity, hidden, top_k)
    warmup = _inputs(5, hidden, top_k)
    assert stage(warmup, workspace, kperm) == 1  # compiles outside capture
    stage(warmup, reference, kperm, fused=False)
    static = {rows: _inputs(rows, hidden, top_k) for rows in (7, 3)}
    graphs = {}
    for rows, inputs in static.items():
        graphs[rows] = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graphs[rows]):
            assert stage(inputs, workspace, kperm) == 1
    for step, rows in enumerate((7, 3, 7, 3)):
        fresh = _inputs(rows, hidden, top_k, seed=100 + step)
        for target, source in zip(static[rows], fresh, strict=True):
            target.copy_(source)
        graphs[rows].replay()
        stage(fresh, reference, kperm, fused=False)
        _assert_same_bytes(workspace, reference)
        assert bool((workspace[2][rows:] == -1).all())


def _ineligible(case, hidden_states, weights, ids):
    rows, hidden = hidden_states.shape
    if case == "int32_ids":
        ids = ids.to(torch.int32)
    elif case == "fp32_hidden":
        hidden_states = hidden_states.float()
    elif case == "strided_ids":
        ids = ids.repeat_interleave(2, dim=1)[:, ::2]
    elif case == "unaligned_hidden":
        flat = torch.zeros(rows * hidden + 1, dtype=torch.bfloat16, device="cuda")
        flat[1:] = hidden_states.flatten()
        hidden_states = flat[1:].view(rows, hidden)
    return hidden_states, weights, ids


@pytest.mark.parametrize(
    "case",
    [
        "int32_ids",
        "fp32_hidden",
        "strided_ids",
        "unaligned_hidden",
        "unaligned_payload",
        "aliased_ids",
        "switch_off",
    ],
)
@pytest.mark.parametrize("kperm", [0, 64])
def test_fused_stage_falls_back_to_torch(stage, case, kperm):
    hidden, top_k, capacity = 256, 8, 9
    inputs = _inputs(6, hidden, top_k)
    reference = _poisoned_planes(capacity, hidden, top_k)
    assert stage(inputs, reference, kperm) == 1
    workspace = _poisoned_planes(capacity, hidden, top_k)
    if case == "unaligned_payload":  # the byte-wise K-permuted Torch copy
        flat = torch.full(
            (capacity * hidden + 1,), _POISON, dtype=torch.uint8, device="cuda"
        )
        payload = flat[1:].view(capacity, hidden).view(torch.float8_e4m3fn)
        workspace = (payload, *workspace[1:])
    if case == "aliased_ids":  # the ids already live in the routing plane
        workspace[2][:6] = inputs[2]
        inputs = (*inputs[:2], workspace[2][:6])
    taken = stage(
        _ineligible(case, *inputs), workspace, kperm, fused=case != "switch_off"
    )
    assert taken == 0
    _assert_same_bytes(workspace, reference)
    # The same layout on the CPU is refused, not compiled or cached.
    assert not stage.module.fused_stage(*(t.cpu() for t in (*inputs, *workspace)))


@pytest.mark.parametrize(
    "hidden,kperm", [(256, 16), (256, True), (256, False), (256, 64.0), (96, 64)]
)
@pytest.mark.parametrize("rows", [0, 3])
def test_stage_rejects_bad_payload_kperm(stage, hidden, kperm, rows):
    with pytest.raises(ValueError, match="payload_kperm must be 0, 32 or 64"):
        stage(_inputs(rows, hidden, 8), _poisoned_planes(4, hidden, 8), kperm)


def test_fused_stage_first_use_inside_capture(stage, monkeypatch):
    hidden, top_k, capacity = 256, 8, 9
    inputs = _inputs(6, hidden, top_k)
    reference = _poisoned_planes(capacity, hidden, top_k)
    stage(inputs, reference, fused=False)  # the Torch quantizer is warm
    monkeypatch.setattr(stage.module, "_KERNELS", {})
    workspace = _poisoned_planes(capacity, hidden, top_k)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        assert stage(inputs, workspace) == 0  # no compile inside capture
    assert not stage.module._KERNELS
    graph.replay()
    _assert_same_bytes(workspace, reference)
    assert stage(inputs, workspace) == 1


def test_fused_stage_build_failure_keeps_torch_path(stage, monkeypatch):
    hidden, top_k, capacity = 256, 8, 9
    inputs = _inputs(6, hidden, top_k)
    reference = _poisoned_planes(capacity, hidden, top_k)
    stage(inputs, reference, fused=False)

    def broken(*args):
        raise RuntimeError("no compiler")

    monkeypatch.setattr(stage.module, "_KERNELS", {})
    monkeypatch.setattr(stage.module, "_compile", broken)
    workspace = _poisoned_planes(capacity, hidden, top_k)
    with pytest.warns(RuntimeWarning, match="fused SM90 staging is disabled"):
        assert stage(inputs, workspace) == 0
    _assert_same_bytes(workspace, reference)
    with warnings.catch_warnings():
        # The failure is remembered: no second build, no second warning.
        warnings.filterwarnings("error", message="fused SM90 staging")
        assert stage(inputs, workspace) == 0
    assert list(stage.module._KERNELS.values()) == [None]
