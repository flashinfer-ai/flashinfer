"""
Copyright (c) 2026 by FlashInfer team.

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
Numerical accuracy tests for b12x Fused MoE on SM120/SM121 GPUs.

These are SM120-only APIs that take bf16 input directly (no x_sf needed).
The kernel fuses quantization + routing + FC1 + activation + FC2 + scatter.

This test file covers both APIs:
1. Functional API: `b12x_fused_moe`
2. Wrapper API: `B12xMoEWrapper`

Tests include:
- Numerical accuracy against reference implementation (SiLU and ReLU2)
- CUDA graph capture and replay
- API consistency between functional and wrapper APIs
- Micro kernel path for small decode batches
- ReLU2 (non-gated) activation for Nemotron-Super
"""

import ast
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from flashinfer.cute_dsl import is_cute_dsl_available
from .utils import (
    check_accuracy,
    compute_reference_moe_fp4,
    compute_reference_moe_mxfp4_w4a4,
    compute_reference_moe_relu2,
    create_b12x_moe_tensors as create_moe_tensors,
    create_b12x_mxfp4_moe_tensors,
    create_relu2_moe_tensors,
    quant_dequant_fp4_reference,
)


def is_sm120_family():
    """Check for SM120 family (SM120, SM121)."""
    if not torch.cuda.is_available():
        return False
    props = torch.cuda.get_device_properties(0)
    return props.major == 12


def _is_sm12x_supported():
    """Check SM120/SM121 support using repo-standard utility checks."""
    from flashinfer.utils import is_sm120a_supported, is_sm121a_supported

    if not torch.cuda.is_available():
        return False
    device = torch.device("cuda")
    return is_sm120a_supported(device) or is_sm121a_supported(device)


def _cuda_13_or_newer():
    """b12x fused MoE kernels require the CUDA 13 toolkit."""
    try:
        from flashinfer.jit.cpp_ext import get_cuda_version

        return get_cuda_version().major >= 13
    except Exception:
        return False


# Skip decorators
cute_dsl_available = pytest.mark.skipif(
    not is_cute_dsl_available(), reason="CuteDSL not available"
)
sm120_required = pytest.mark.skipif(
    not _is_sm12x_supported(),
    reason="Requires SM120/SM121 GPU with CUDA 12.8+",
)
cuda_13_required = pytest.mark.skipif(
    not _cuda_13_or_newer(),
    reason="b12x fused MoE requires CUDA 13 or later",
)

_STATIC_CUTOVER_ENV_VARS = (
    "FLASHINFER_B12X_W4A16_STATIC_COMPACT_CUTOVER_PAIRS",
    "B12X_W4A16_STATIC_COMPACT_CUTOVER_PAIRS",
    "FLASHINFER_B12X_STATIC_COMPACT_CUTOVER_PAIRS",
    "B12X_STATIC_COMPACT_CUTOVER_PAIRS",
)


def _clear_static_cutover_env(monkeypatch):
    for name in _STATIC_CUTOVER_ENV_VARS:
        monkeypatch.delenv(name, raising=False)


# =============================================================================
# Unit regressions for SM120 dispatch decisions
# =============================================================================


@cute_dsl_available
@pytest.mark.parametrize(
    "overrides,expected",
    [
        ({}, True),
        ({"activation": "relu2"}, False),
        ({"sf_vec_size": 8}, False),
        ({"mma_tiler_mn": (64, 128)}, False),
        ({"hidden_size": 16384}, True),
        ({"hidden_size": 16385}, False),
        ({"intermediate_size": 512}, True),
        ({"intermediate_size": 640}, False),
        ({"num_topk": 16}, True),
        ({"num_topk": 17}, False),
        ({"num_topk": 32, "share_input_across_experts": True}, True),
        ({"num_topk": 33, "share_input_across_experts": True}, False),
    ],
)
def test_gated_dynamic_optimized_capability_bounds(overrides, expected):
    """Unsafe Q0/Q1 and route-cache shapes must use the generic fallback."""
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_dynamic_kernel import (
        _can_use_gated_optimized_kernel,
    )

    kwargs = dict(
        activation="silu",
        sf_vec_size=16,
        mma_tiler_mn=(128, 128),
        hidden_size=4096,
        intermediate_size=512,
        num_topk=10,
        share_input_across_experts=False,
    )
    kwargs.update(overrides)

    assert _can_use_gated_optimized_kernel(**kwargs) is expected


@cute_dsl_available
def test_gated_dynamic_constructor_rejects_unsupported_geometry():
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x._moe_dynamic.gated import (
        MoEGatedDynamicKernel,
    )

    with pytest.raises(ValueError, match="16-element scale blocks"):
        MoEGatedDynamicKernel(sf_vec_size=8, mma_tiler_mn=(128, 128))
    with pytest.raises(ValueError, match="M128xN128"):
        MoEGatedDynamicKernel(sf_vec_size=16, mma_tiler_mn=(256, 128))


@cute_dsl_available
@pytest.mark.parametrize(
    "overrides,expected_gated",
    [
        ({}, True),
        ({"hidden_size": 16512}, False),
        ({"intermediate_size": 640}, False),
        ({"num_topk": 17}, False),
        ({"num_topk": 32, "share_input_across_experts": True}, True),
        ({"num_topk": 33, "share_input_across_experts": True}, False),
    ],
)
def test_dynamic_kernel_factory_falls_back_for_unsupported_gated_shapes(
    overrides, expected_gated
):
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x._moe_dynamic.gated import (
        MoEGatedDynamicKernel,
    )
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_dynamic_kernel import (
        MoEDynamicKernel,
    )

    kwargs = dict(
        sf_vec_size=16,
        mma_tiler_mn=(128, 128),
        activation="silu",
        hidden_size=4096,
        intermediate_size=512,
        num_topk=10,
        share_input_across_experts=False,
    )
    kwargs.update(overrides)

    kernel = MoEDynamicKernel(**kwargs)
    assert isinstance(kernel, MoEGatedDynamicKernel) is expected_gated
    if kwargs["num_topk"] > 32:
        assert kernel.share_input_across_experts is False


@cute_dsl_available
def test_w4a16_static_tiler_uses_64_when_intermediate_not_128_aligned():
    """The W4A16 backend must not use a 128-wide N tile for n=64 mod 128."""
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_w4a16_kernel import (
        _select_tile_config,
    )

    _, tile_n, _, _ = _select_tile_config(
        problem_m=32,
        problem_n=192,
        problem_k=256,
        top_k=2,
        moe_block_size=64,
        sms=1,
        max_shared_mem=101_376,
    )

    assert tile_n == 64


def _ultra_fc2_tile_fits(**overrides):
    """Qwen3.6-35B-A3B decode FC2 (N=2048, K=512) with the TC-decode ultra tile."""
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_w4a16_kernel import (
        _candidate_tile_fits,
    )

    kwargs = dict(
        problem_n=2048,
        problem_k=512,
        cta_m_blocks=1,
        tile_n=512,
        tile_k=32,
        cta_threads=256,
        max_shared_mem=101_376 - 512,
        scale_format="e4m3_k16",
        weight_layout="packed",
    )
    kwargs.update(overrides)
    return _candidate_tile_fits(**kwargs)


@cute_dsl_available
def test_w4a16_forced_tile_validation_accepts_tc_decode_ultra_fc2_tile():
    """The selector's tile_k=32 ultra FC2 tile sits below the search floor but
    must survive the force_tile_config re-pin across the custom-op boundary."""
    assert not _ultra_fc2_tile_fits()
    assert _ultra_fc2_tile_fits(enforce_search_floor=False)


@cute_dsl_available
def test_w4a16_forced_tile_validation_keeps_correctness_constraints():
    """Relaxing the search floor must not admit misaligned or oversized tiles."""
    assert not _ultra_fc2_tile_fits(enforce_search_floor=False, tile_k=8)
    assert not _ultra_fc2_tile_fits(enforce_search_floor=False, tile_n=768)
    assert not _ultra_fc2_tile_fits(enforce_search_floor=False, max_shared_mem=1024)


@cute_dsl_available
@sm120_required
@cuda_13_required
def test_w4a16_tc_decode_ultra_fc2_tile_survives_custom_op_repin():
    """Regression for the W4A16 decode crash on Qwen3.6-35B-A3B shapes: the
    auto-selected (tile_k=32, tile_n=512) FC2 tile is re-pinned through
    force_tile_config by the torch custom op and must compile to the same
    geometry instead of raising ``force_tile_config fc2 tile ... does not fit``.
    """
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_w4a16_kernel import (
        compile_w4a16_fused_moe,
    )

    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    selected_ultra = False
    for size_m in (1, 2, 4):
        kwargs = dict(
            size_m=size_m,
            hidden_size=2048,
            intermediate_size=512,
            num_experts=128,
            top_k=8,
            activation="silu",
            apply_router_weight_on_input=False,
            zero_fc2_output=False,
            moe_block_size=8,
            max_m_blocks=16,
            element_dtype="bf16",
            sms=props.multi_processor_count,
            max_shared_mem=props.shared_memory_per_block_optin,
            weight_layout="packed",
            scale_format="e4m3_k16",
            w13_layout="packed",
            direct_topk_routes=True,
            tc_decode_fused_sum=True,
        )
        auto = compile_w4a16_fused_moe(**kwargs)
        tiles = (auto.fc1_tile_k, auto.fc1_tile_n, auto.fc2_tile_k, auto.fc2_tile_n)
        selected_ultra |= tiles[2:] == (32, 512)
        repinned = compile_w4a16_fused_moe(**kwargs, force_tile_config=tiles)
        assert (
            repinned.fc1_tile_k,
            repinned.fc1_tile_n,
            repinned.fc2_tile_k,
            repinned.fc2_tile_n,
        ) == tiles
    assert selected_ultra, "shape no longer reaches the TC-decode ultra FC2 tile"


@cute_dsl_available
def test_w4a16_quant_mode_selects_internal_workspace(monkeypatch):
    """Callers provide quant_mode; dispatch owns the concrete workspace type."""
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_dispatch

    captured = {}

    def fake_allocate(**kwargs):
        captured.update(kwargs)
        return "w4a16-workspace"

    monkeypatch.setattr(moe_dispatch, "_allocate_sm120_w4a16_workspace", fake_allocate)

    workspace = moe_dispatch.allocate_sm120_moe_workspace(
        state_E=1,
        weight_E=1,
        routed_rows=64,
        k=256,
        n=192,
        num_topk=2,
        device=torch.device("cuda"),
        quant_mode="w4a16",
    )

    assert workspace == "w4a16-workspace"
    assert captured["routed_rows"] == 64
    assert captured["k"] == 256
    assert captured["n"] == 192


@cute_dsl_available
def test_capacity_growth_never_frees_a_capture_pinned_workspace(monkeypatch):
    """A workspace served during CUDA graph capture must survive FIFO eviction.

    Replaying a captured CUDA graph touches the workspace buffers by raw
    address. A capacity growth retires the cached workspace, and the FIFO
    holds only _RETIRED_WORKSPACES_MAX of them, so capture-time cache hits
    are pinned: eviction must never free one.
    """
    import weakref

    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_dispatch

    class FakeWorkspace:
        def __init__(self, routed_rows):
            self.routed_rows_capacity = routed_rows
            self.max_rows = routed_rows

    cache_before = dict(moe_dispatch._WORKSPACE_CACHE)
    retired_before = list(moe_dispatch._RETIRED_WORKSPACES)
    pinned_before = list(moe_dispatch._GRAPH_PINNED_WORKSPACES)

    def fake_allocate(**kwargs):
        return FakeWorkspace(kwargs["routed_rows"])

    monkeypatch.setattr(moe_dispatch, "allocate_sm120_moe_workspace", fake_allocate)
    # The real refuse guard asks the CUDA runtime whether a capture is
    # underway, which needs a driver; this test is CPU-only. Stand it down:
    # with no capture active the guard is a pass-through anyway.
    monkeypatch.setattr(moe_dispatch, "_refuse_during_capture", lambda _what: None)

    def call(routed_rows):
        return moe_dispatch._get_cached_workspace(
            backend="w4a16",
            state_E=4,
            weight_E=4,
            routed_rows=routed_rows,
            k=256,
            n=192,
            num_topk=2,
            device=torch.device("cpu"),
            quant_mode="w4a16",
        )

    try:
        # Warm up outside capture, then let capture pin the cached workspace.
        warm = call(16)
        monkeypatch.setattr(moe_dispatch, "_is_cuda_graph_capturing", lambda: True)
        assert call(16) is warm

        # Nine growth retirements on one cache key: the FIFO (max 8) evicts
        # the oldest retired workspace -- the pinned one. It must stay alive.
        monkeypatch.setattr(moe_dispatch, "_is_cuda_graph_capturing", lambda: False)
        unpinned = None
        for i, rows in enumerate((32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)):
            ws = call(rows)
            if i == 0:
                unpinned = ws

        # Judge retention on stored weakrefs: the test's own strong
        # references must be dropped first, or the pin check is vacuous
        # and the eviction check can never observe the free.
        warm_ref = weakref.ref(warm)
        unpinned_ref = weakref.ref(unpinned)
        del warm, unpinned
        assert warm_ref() is not None

        # One more retirement evicts the oldest unpinned workspace as before.
        call(16384)
        assert unpinned_ref() is None
    finally:
        moe_dispatch._WORKSPACE_CACHE.clear()
        moe_dispatch._WORKSPACE_CACHE.update(cache_before)
        moe_dispatch._RETIRED_WORKSPACES[:] = retired_before
        moe_dispatch._GRAPH_PINNED_WORKSPACES[:] = pinned_before


@cute_dsl_available
def test_capture_pin_compares_real_workspaces_by_identity(monkeypatch):
    """Re-warming with equal geometry must pin the fresh workspace without tensor equality.

    Workspace dataclasses generate ``__eq__``, which compares tensor fields
    (for W4A16, e.g. ``intermediate_cache13``). After
    ``clear_sm120_moe_caches()``, a re-warmed workspace with the same scalar
    geometry is a distinct object; list membership against an already-pinned
    workspace would evaluate tensor truth values and raise
    ``Boolean value of Tensor with more than one element is ambiguous`` during
    graph capture. Pin membership must compare by identity.
    """
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_dispatch

    cache_before = dict(moe_dispatch._WORKSPACE_CACHE)
    retired_before = list(moe_dispatch._RETIRED_WORKSPACES)
    pinned_before = list(moe_dispatch._GRAPH_PINNED_WORKSPACES)

    # Real workspace allocation on CPU: only get_num_sm needs a GPU.
    monkeypatch.setattr(moe_dispatch, "get_num_sm", lambda _device: 120)
    monkeypatch.setattr(moe_dispatch, "_refuse_during_capture", lambda _what: None)

    def allocate(**kwargs):
        return moe_dispatch._allocate_sm120_w4a16_workspace(
            state_E=kwargs["state_E"],
            weight_E=kwargs["weight_E"],
            routed_rows=kwargs["routed_rows"],
            k=kwargs["k"],
            n=kwargs["n"],
            num_topk=kwargs["num_topk"],
            device=kwargs["device"],
            activation=kwargs.get("activation", "silu"),
        )

    monkeypatch.setattr(moe_dispatch, "allocate_sm120_moe_workspace", allocate)

    def call():
        return moe_dispatch._get_cached_workspace(
            backend="w4a16",
            state_E=4,
            weight_E=4,
            routed_rows=64,
            k=256,
            n=192,
            num_topk=2,
            device=torch.device("cpu"),
            quant_mode="w4a16",
        )

    try:
        first = call()
        monkeypatch.setattr(moe_dispatch, "_is_cuda_graph_capturing", lambda: True)
        assert call() is first

        # clear_sm120_moe_caches() drops the cache but retains graph pins; the
        # next warm allocates a distinct workspace with identical scalar fields
        # and freshly allocated (distinct) tensor buffers.
        moe_dispatch._WORKSPACE_CACHE.clear()
        monkeypatch.setattr(moe_dispatch, "_is_cuda_graph_capturing", lambda: False)
        second = call()
        assert second is not first
        assert type(second) is type(first)
        assert (second.state_E, second.weight_E, second.max_rows) == (
            first.state_E,
            first.weight_E,
            first.max_rows,
        )
        assert second.intermediate_cache13.data_ptr() != (
            first.intermediate_cache13.data_ptr()
        )

        monkeypatch.setattr(moe_dispatch, "_is_cuda_graph_capturing", lambda: True)
        assert call() is second
        assert sum(p is first for p in moe_dispatch._GRAPH_PINNED_WORKSPACES) == 1
        assert sum(p is second for p in moe_dispatch._GRAPH_PINNED_WORKSPACES) == 1
    finally:
        moe_dispatch._WORKSPACE_CACHE.clear()
        moe_dispatch._WORKSPACE_CACHE.update(cache_before)
        moe_dispatch._RETIRED_WORKSPACES[:] = retired_before
        moe_dispatch._GRAPH_PINNED_WORKSPACES[:] = pinned_before


@cute_dsl_available
def test_sm120_backend_cutovers_are_precision_specific(monkeypatch):
    """W4A16 bypasses NVFP4 static/dynamic cutovers via quant_mode."""
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_dispatch

    _clear_static_cutover_env(monkeypatch)
    moe_dispatch._STATIC_COMPACT_CUTOVER_PAIRS_CACHE.clear()
    try:
        # NVFP4's retained static implementation owns a wider band (1024
        # routed pairs) than MXFP4's generic implementation (640 pairs).
        assert (
            moe_dispatch.select_sm120_moe_backend(
                num_tokens=128,
                num_topk=8,
                activation_precision="fp4",
            )
            == "static"
        )
        assert (
            moe_dispatch.select_sm120_moe_backend(
                num_tokens=129,
                num_topk=8,
                activation_precision="fp4",
            )
            == "dynamic"
        )
        assert (
            moe_dispatch.select_sm120_moe_backend(
                num_tokens=81,
                num_topk=8,
                quant_mode="mxfp4",
            )
            == "dynamic"
        )
        assert (
            moe_dispatch.select_sm120_moe_backend(
                num_tokens=16,
                num_topk=8,
                quant_mode="w4a16",
            )
            == "w4a16"
        )
        assert (
            moe_dispatch.select_sm120_moe_backend(
                num_tokens=1024,
                num_topk=8,
                quant_mode="w4a16",
            )
            == "w4a16"
        )
    finally:
        moe_dispatch._STATIC_COMPACT_CUTOVER_PAIRS_CACHE.clear()


@cute_dsl_available
def test_static_workspace_uses_disjoint_route_output_scratch():
    """Route partials must never alias live packed activations."""
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_dispatch

    workspace = moe_dispatch.allocate_sm120_static_workspace(
        state_E=8,
        weight_E=8,
        max_rows=256,
        k=1536,
        n=768,
        num_topk=2,
        device=torch.device("cpu"),
        quant_mode="nvfp4",
    )

    assert workspace.route_output_scratch.shape == (256, 3, 1536)
    packed_begin = workspace.packed_input.data_ptr()
    packed_end = packed_begin + workspace.packed_input.nbytes
    route_begin = workspace.route_output_scratch.data_ptr()
    route_end = route_begin + workspace.route_output_scratch.nbytes
    assert max(packed_begin, route_begin) >= min(packed_end, route_end)


@cute_dsl_available
def test_dynamic_workspace_keeps_native_n128_geometry():
    """Static retained-group padding must not leak into dynamic geometry."""
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_dispatch

    workspace = moe_dispatch.allocate_sm120_dynamic_workspace(
        state_E=2,
        weight_E=2,
        routed_rows=2048,
        k=256,
        n=640,
        num_topk=2,
        device=torch.device("cpu"),
        quant_mode="nvfp4",
    )

    assert workspace.n == 640


@cute_dsl_available
def test_static_workspace_rejects_undersized_shared_capacity():
    """A legacy 640-row workspace cannot serve the widened 1024-row band."""
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_dispatch

    workspace = moe_dispatch.allocate_sm120_static_workspace(
        state_E=8,
        weight_E=8,
        max_rows=640,
        k=256,
        n=256,
        num_topk=8,
        device=torch.device("cpu"),
        quant_mode="nvfp4",
    )

    with pytest.raises(ValueError, match="capacity is too small"):
        moe_dispatch._validate_static_workspace_for_launch(
            workspace,
            state_E=8,
            weight_E=8,
            routed_rows=1024,
            k=256,
            n=256,
            num_topk=8,
            device=torch.device("cpu"),
            activation_precision="fp4",
            quant_mode="nvfp4",
        )


@cute_dsl_available
def test_static_workspace_rejects_wrong_type_and_geometry():
    """Injected workspaces must match the selected static ABI exactly."""
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_dispatch

    validation_args = dict(
        state_E=8,
        weight_E=8,
        routed_rows=256,
        k=256,
        n=256,
        num_topk=8,
        device=torch.device("cpu"),
        activation_precision="fp4",
        quant_mode="nvfp4",
    )
    with pytest.raises(ValueError, match="must be Sm120StaticMoEWorkspace"):
        moe_dispatch._validate_static_workspace_for_launch(object(), **validation_args)

    workspace = moe_dispatch.allocate_sm120_static_workspace(
        state_E=8,
        weight_E=8,
        max_rows=256,
        k=256,
        n=256,
        num_topk=8,
        device=torch.device("cpu"),
        quant_mode="nvfp4",
    )
    with pytest.raises(ValueError, match="workspace n mismatch"):
        moe_dispatch._validate_static_workspace_for_launch(
            workspace, **{**validation_args, "n": 512}
        )

    workspace.token_map = workspace.token_map[:, :-1]
    with pytest.raises(ValueError, match="workspace token_map mismatch"):
        moe_dispatch._validate_static_workspace_for_launch(workspace, **validation_args)


@cute_dsl_available
@pytest.mark.parametrize(
    "field",
    [
        "barrier_count",
        "barrier_epoch",
        "active_expert_count",
        "weight_expert_ids",
        "global_to_local_expert",
        "compact_topk_ids",
        "virt_route_scratch",
        "route_output_scratch",
        "packed_a_view",
        "packed_a_flat",
        "scale_flat",
        "dm_barrier_count",
        "dm_barrier_epoch",
        "dm_intermediate",
    ],
)
def test_static_workspace_rejects_incomplete_kernel_tensor_contract(field):
    """Every fixed-shape tensor consumed by a reachable static path is checked."""
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_dispatch

    validation_args = dict(
        state_E=8,
        weight_E=8,
        routed_rows=256,
        k=1536,
        n=768,
        num_topk=2,
        device=torch.device("cpu"),
        activation_precision="fp4",
        quant_mode="nvfp4",
    )
    workspace = moe_dispatch.allocate_sm120_static_workspace(
        state_E=8,
        weight_E=8,
        max_rows=256,
        k=1536,
        n=768,
        num_topk=2,
        device=torch.device("cpu"),
        quant_mode="nvfp4",
    )
    value = getattr(workspace, field)
    assert isinstance(value, torch.Tensor)
    setattr(workspace, field, value.reshape(-1)[:-1])
    with pytest.raises(ValueError, match=rf"workspace {field} mismatch"):
        moe_dispatch._validate_static_workspace_for_launch(workspace, **validation_args)


@cute_dsl_available
def test_static_workspace_rejects_broken_derived_view_aliases():
    """Shape-compatible replacement views may not point at unrelated storage."""
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_dispatch

    validation_args = dict(
        state_E=8,
        weight_E=8,
        routed_rows=256,
        k=256,
        n=256,
        num_topk=8,
        device=torch.device("cpu"),
        activation_precision="fp4",
        quant_mode="nvfp4",
    )
    for field in ("packed_a_view", "packed_a_flat", "scale_flat"):
        workspace = moe_dispatch.allocate_sm120_static_workspace(
            state_E=8,
            weight_E=8,
            max_rows=256,
            k=256,
            n=256,
            num_topk=8,
            device=torch.device("cpu"),
            quant_mode="nvfp4",
        )
        setattr(workspace, field, torch.empty_like(getattr(workspace, field)))
        with pytest.raises(ValueError, match=rf"{field} must alias"):
            moe_dispatch._validate_static_workspace_for_launch(
                workspace, **validation_args
            )


@cute_dsl_available
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_static_workspace_accepts_equivalent_cuda_device_forms():
    """An index-less CUDA allocation matches its resolved current device."""
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_dispatch

    current_device = torch.cuda.current_device()
    workspace = moe_dispatch.allocate_sm120_static_workspace(
        state_E=8,
        weight_E=8,
        max_rows=256,
        k=256,
        n=256,
        num_topk=8,
        device=torch.device("cuda"),
        quant_mode="nvfp4",
    )
    moe_dispatch._validate_static_workspace_for_launch(
        workspace,
        state_E=8,
        weight_E=8,
        routed_rows=256,
        k=256,
        n=256,
        num_topk=8,
        device=torch.device("cuda", current_device),
        activation_precision="fp4",
        quant_mode="nvfp4",
    )


@cute_dsl_available
def test_w4a16_static_cutover_env_override_is_precision_scoped(monkeypatch):
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_dispatch

    _clear_static_cutover_env(monkeypatch)
    moe_dispatch._STATIC_COMPACT_CUTOVER_PAIRS_CACHE.clear()
    monkeypatch.setenv("FLASHINFER_B12X_W4A16_STATIC_COMPACT_CUTOVER_PAIRS", "256")
    try:
        assert moe_dispatch._get_static_compact_cutover_pairs("fp4") == 640
        assert (
            moe_dispatch.select_sm120_moe_backend(
                num_tokens=32,
                num_topk=8,
                quant_mode="w4a16",
            )
            == "w4a16"
        )
        assert (
            moe_dispatch.select_sm120_moe_backend(
                num_tokens=33,
                num_topk=8,
                quant_mode="w4a16",
            )
            == "w4a16"
        )
    finally:
        moe_dispatch._STATIC_COMPACT_CUTOVER_PAIRS_CACHE.clear()

    moe_dispatch._STATIC_COMPACT_CUTOVER_PAIRS_CACHE.clear()
    monkeypatch.setenv("FLASHINFER_B12X_STATIC_COMPACT_CUTOVER_PAIRS", "256")
    try:
        assert moe_dispatch._get_static_compact_cutover_pairs("fp4") == 256
        assert (
            moe_dispatch.select_sm120_moe_backend(
                num_tokens=32,
                num_topk=8,
                quant_mode="nvfp4",
            )
            == "static"
        )
        assert (
            moe_dispatch.select_sm120_moe_backend(
                num_tokens=33,
                num_topk=8,
                quant_mode="nvfp4",
            )
            == "dynamic"
        )
    finally:
        moe_dispatch._STATIC_COMPACT_CUTOVER_PAIRS_CACHE.clear()


@cute_dsl_available
def test_w4a16_direct_micro_rejects_cutlass45_wide_multi_token_shape(monkeypatch):
    """The former direct-micro rejected shape now uses the W4A16 backend."""
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_dispatch

    captured = {}

    def fake_allocate(**kwargs):
        captured.update(kwargs)
        return "w4a16-workspace"

    monkeypatch.setattr(moe_dispatch, "_allocate_sm120_w4a16_workspace", fake_allocate)

    workspace = moe_dispatch.allocate_sm120_moe_workspace(
        state_E=32,
        weight_E=32,
        routed_rows=4 * 8,
        k=4096,
        n=4096,
        num_topk=8,
        device=torch.device("cuda"),
        quant_mode="w4a16",
    )

    assert workspace == "w4a16-workspace"
    assert captured["k"] == 4096
    assert captured["n"] == 4096
    assert captured["routed_rows"] == 32


@cute_dsl_available
def test_w4a16_direct_micro_shape_guard_rejects_cached_wide_shape(monkeypatch):
    """Wide-shape graph coverage is now expressed as W4A16 workspace capacity."""
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_dispatch
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_w4a16_host import (
        max_w4a16_route_capacity,
    )

    routed_rows = 4 * 8
    route_slots, route_blocks = max_w4a16_route_capacity(routed_rows, 32)
    monkeypatch.setattr(moe_dispatch, "get_num_sm", lambda device: 120)
    (
        workspace_slots,
        workspace_blocks,
        fc1_scratch,
        fc2_scratch,
        fc1_cols,
    ) = moe_dispatch._w4a16_workspace_geometry(
        routed_rows=routed_rows,
        route_num_experts=32,
        num_topk=8,
        k=4096,
        n=4096,
        is_gated=True,
        device=torch.device("cuda"),
    )

    assert workspace_slots >= route_slots
    assert workspace_blocks >= route_blocks
    assert fc1_cols == 8192
    assert fc1_scratch > 0
    assert fc2_scratch > 0


@cute_dsl_available
def test_legacy_static_dynamic_allocators_reject_w4a16():
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_dispatch

    kwargs = dict(
        state_E=1,
        weight_E=1,
        k=256,
        n=512,
        num_topk=2,
        device=torch.device("cuda"),
        activation_precision="bf16",
    )
    with pytest.raises(ValueError, match="allocate_sm120_moe_workspace"):
        moe_dispatch.allocate_sm120_static_workspace(max_rows=64, **kwargs)
    with pytest.raises(ValueError, match="allocate_sm120_moe_workspace"):
        moe_dispatch.allocate_sm120_dynamic_workspace(routed_rows=64, **kwargs)


def _fake_cuda_13_version():
    class CudaVersion:
        major = 13

        def __str__(self):
            return "13.0"

    return CudaVersion()


def test_functional_cuda_graph_capture_requires_output(monkeypatch):
    from flashinfer.fused_moe.cute_dsl import b12x_moe as b12x_moe_mod
    from flashinfer.jit import cpp_ext

    monkeypatch.setattr(cpp_ext, "get_cuda_version", _fake_cuda_13_version)
    monkeypatch.setattr(b12x_moe_mod, "_is_cuda_graph_capturing", lambda: True)

    x = torch.empty((1, 16), dtype=torch.bfloat16)
    weight = torch.empty((1, 1, 1), dtype=torch.uint8)
    scale = torch.empty((1, 1, 1), dtype=torch.float8_e4m3fn)
    alpha = torch.ones((1,), dtype=torch.float32)
    topk_ids = torch.zeros((1, 1), dtype=torch.int32)
    topk_weights = torch.ones((1, 1), dtype=torch.float32)

    with pytest.raises(RuntimeError, match="pre-allocated output"):
        b12x_moe_mod.b12x_fused_moe(
            x=x,
            w1_weight=weight,
            w1_weight_sf=scale,
            w1_alpha=alpha,
            fc2_input_scale=alpha,
            w2_weight=weight,
            w2_weight_sf=scale,
            w2_alpha=alpha,
            token_selected_experts=topk_ids,
            token_final_scales=topk_weights,
            num_experts=1,
            top_k=1,
            quant_mode="w4a16",
        )


@cute_dsl_available
def test_functional_api_passes_source_format_to_dispatch(monkeypatch):
    from flashinfer.fused_moe.cute_dsl import b12x_moe as b12x_moe_mod
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_dispatch
    from flashinfer.jit import cpp_ext

    monkeypatch.setattr(cpp_ext, "get_cuda_version", _fake_cuda_13_version)
    captured = {}

    def fake_launch(**kwargs):
        captured.update(kwargs)
        return kwargs["scatter_output"]

    monkeypatch.setattr(moe_dispatch, "launch_sm120_moe", fake_launch)

    x = torch.empty((1, 16), dtype=torch.bfloat16)
    weight = torch.empty((1, 32, 8), dtype=torch.uint8)
    scale = torch.empty((1, 32, 1), dtype=torch.float8_e4m3fn)
    alpha = torch.ones((1,), dtype=torch.float32)
    topk_ids = torch.zeros((1, 1), dtype=torch.int32)
    topk_weights = torch.ones((1, 1), dtype=torch.float32)

    output = b12x_moe_mod.b12x_fused_moe(
        x=x,
        w1_weight=weight,
        w1_weight_sf=scale,
        w1_alpha=alpha,
        w2_weight=weight,
        w2_weight_sf=scale,
        w2_alpha=alpha,
        token_selected_experts=topk_ids,
        token_final_scales=topk_weights,
        num_experts=1,
        top_k=1,
        quant_mode="w4a16",
        source_format="compressed_tensors",
    )

    assert output is captured["scatter_output"]
    assert captured["source_format"] == "compressed_tensors"


@cute_dsl_available
def test_wrapper_stores_and_passes_source_format(monkeypatch):
    from flashinfer.fused_moe.cute_dsl import b12x_moe as b12x_moe_mod
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_dispatch
    from flashinfer.jit import cpp_ext

    monkeypatch.setattr(cpp_ext, "get_cuda_version", _fake_cuda_13_version)
    captured = {}

    def fake_launch(**kwargs):
        captured.update(kwargs)
        return kwargs["scatter_output"]

    monkeypatch.setattr(moe_dispatch, "launch_sm120_moe", fake_launch)
    moe = b12x_moe_mod.B12xMoEWrapper(
        num_experts=1,
        top_k=1,
        hidden_size=16,
        intermediate_size=16,
        use_cuda_graph=False,
        quant_mode="w4a16",
        source_format="compressed_tensors",
    )

    x = torch.empty((1, 16), dtype=torch.bfloat16)
    weight = torch.empty((1, 32, 8), dtype=torch.uint8)
    scale = torch.empty((1, 32, 1), dtype=torch.float8_e4m3fn)
    alpha = torch.ones((1,), dtype=torch.float32)
    topk_ids = torch.zeros((1, 1), dtype=torch.int32)
    topk_weights = torch.ones((1, 1), dtype=torch.float32)

    output = moe.run(
        x=x,
        w1_weight=weight,
        w1_weight_sf=scale,
        w1_alpha=alpha,
        w2_weight=weight,
        w2_weight_sf=scale,
        w2_alpha=alpha,
        token_selected_experts=topk_ids,
        token_final_scales=topk_weights,
    )

    assert moe.source_format == "compressed_tensors"
    assert output is captured["scatter_output"]
    assert captured["source_format"] == "compressed_tensors"


@cute_dsl_available
def test_dispatch_rejects_nvfp4_compressed_tensors_source_format():
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_dispatch

    x = torch.empty((1, 16), dtype=torch.bfloat16)
    weight = torch.empty((1, 32, 8), dtype=torch.uint8)
    scale = torch.empty((1, 32, 1), dtype=torch.float8_e4m3fn)
    alpha = torch.ones((1,), dtype=torch.float32)
    topk_ids = torch.zeros((1, 1), dtype=torch.int32)
    topk_weights = torch.ones((1, 1), dtype=torch.float32)
    output = torch.empty((1, 16), dtype=torch.bfloat16)

    with pytest.raises(ValueError, match=r"compressed_tensors.*w4a16"):
        moe_dispatch.launch_sm120_moe(
            a=x,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            w1_weight=weight,
            w1_weight_sf=scale,
            w1_alpha=alpha,
            fc2_input_scale=alpha,
            w2_weight=weight,
            w2_weight_sf=scale,
            w2_alpha=alpha,
            num_experts=1,
            top_k=1,
            num_local_experts=1,
            scatter_output=output,
            quant_mode="nvfp4",
            source_format="compressed_tensors",
        )


@cute_dsl_available
def test_w4a16_workspace_validation_rejects_activation_mismatch():
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_dispatch

    workspace = moe_dispatch.Sm120W4A16MoEWorkspace(
        state_E=1,
        weight_E=1,
        max_rows=1,
        k=16,
        n=16,
        num_topk=1,
        device=torch.device("cpu"),
        activation="relu2",
        activation_precision="bf16",
        quant_mode="w4a16",
        routed_rows_capacity=1,
        route_num_experts=1,
        intermediate_cache13=torch.empty((16,), dtype=torch.bfloat16),
        intermediate_cache2=torch.empty((1, 16), dtype=torch.bfloat16),
        fc1_c_tmp=torch.empty((1,), dtype=torch.float32),
        fc2_c_tmp=torch.empty((1,), dtype=torch.float32),
        packed_route_indices=torch.empty((1,), dtype=torch.int32),
        block_expert_ids=torch.empty((1,), dtype=torch.int32),
        packed_route_count=torch.empty((1,), dtype=torch.int32),
        expert_offsets=torch.empty((2,), dtype=torch.int32),
    )

    with pytest.raises(ValueError, match="activation mismatch"):
        moe_dispatch._validate_w4a16_workspace(
            workspace,
            state_E=1,
            weight_E=1,
            routed_rows=1,
            k=16,
            n=16,
            num_topk=1,
            device=torch.device("cpu"),
            activation="silu",
        )


@cute_dsl_available
def test_wrapper_cuda_graph_capture_requires_preallocated_buffers(monkeypatch):
    from flashinfer.fused_moe.cute_dsl import b12x_moe as b12x_moe_mod
    from flashinfer.jit import cpp_ext

    monkeypatch.setattr(cpp_ext, "get_cuda_version", _fake_cuda_13_version)
    moe = b12x_moe_mod.B12xMoEWrapper(
        num_experts=1,
        top_k=1,
        hidden_size=128,
        intermediate_size=16,
        use_cuda_graph=False,
    )
    monkeypatch.setattr(b12x_moe_mod, "_is_cuda_graph_capturing", lambda: True)

    x = torch.empty((1, 128), dtype=torch.bfloat16)
    weight = torch.empty((1, 1, 1), dtype=torch.uint8)
    scale = torch.empty((1, 1, 1), dtype=torch.float8_e4m3fn)
    alpha = torch.ones((1,), dtype=torch.float32)
    topk_ids = torch.zeros((1, 1), dtype=torch.int32)
    topk_weights = torch.ones((1, 1), dtype=torch.float32)

    with pytest.raises(RuntimeError, match=r"use_cuda_graph=True"):
        moe.run(
            x=x,
            w1_weight=weight,
            w1_weight_sf=scale,
            w1_alpha=alpha,
            fc2_input_scale=alpha,
            w2_weight=weight,
            w2_weight_sf=scale,
            w2_alpha=alpha,
            token_selected_experts=topk_ids,
            token_final_scales=topk_weights,
        )


@cute_dsl_available
def test_preallocated_dynamic_workspace_rejects_remapped_experts():
    """Dynamic workspaces index expert buffers directly with global topk ids."""
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_dispatch

    workspace = object.__new__(moe_dispatch.Sm120DynamicMoEWorkspace)
    workspace.activation_precision = "fp4"

    x = torch.empty((1, 256), dtype=torch.bfloat16)
    topk_ids = torch.zeros((1, 1), dtype=torch.int32)
    topk_weights = torch.ones((1, 1), dtype=torch.float32)
    w1 = torch.empty((2, 384, 128), dtype=torch.uint8)
    w1_sf = torch.empty((2, 384, 16), dtype=torch.float8_e4m3fn)
    w2 = torch.empty((2, 256, 96), dtype=torch.uint8)
    w2_sf = torch.empty((2, 256, 12), dtype=torch.float8_e4m3fn)
    alpha = torch.ones((2,), dtype=torch.float32)
    output = torch.empty((1, 256), dtype=torch.bfloat16)

    with pytest.raises(ValueError, match=r"dynamic.*num_local_experts.*num_experts"):
        moe_dispatch.launch_sm120_moe(
            a=x,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            w1_weight=w1,
            w1_weight_sf=w1_sf,
            w1_alpha=alpha,
            fc2_input_scale=torch.ones((1,), dtype=torch.float32),
            w2_weight=w2,
            w2_weight_sf=w2_sf,
            w2_alpha=alpha,
            num_experts=4,
            top_k=1,
            num_local_experts=2,
            scatter_output=output,
            activation_precision="fp4",
            _workspace=workspace,
            _weight_views=object(),
        )


# =============================================================================
# Test Class: Functional API (b12x_fused_moe)
# =============================================================================


@cute_dsl_available
@sm120_required
@cuda_13_required
class TestB12xFunctional:
    """Tests for the functional API: b12x_fused_moe."""

    def test_mxfp4_static_functional_accuracy(self):
        """Native block-32 MXFP4 must cover the normal static dispatch path."""
        from flashinfer import b12x_fused_moe

        # One expert forces more than one physical M tile and guards the
        # block-32 scale-factor tile stride as well as the common static path.
        num_tokens = 256
        hidden_size = intermediate_size = 256
        num_experts, top_k = 1, 1
        tensors = create_b12x_mxfp4_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=top_k,
        )

        actual = b12x_fused_moe(
            x=tensors["x_bf16"],
            w1_weight=tensors["w1_weight"],
            w1_weight_sf=tensors["w1_weight_sf"],
            w1_alpha=tensors["w1_alpha"],
            fc2_input_scale=tensors["fc2_input_scale"],
            w2_weight=tensors["w2_weight"],
            w2_weight_sf=tensors["w2_weight_sf"],
            w2_alpha=tensors["w2_alpha"],
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_experts=num_experts,
            top_k=top_k,
            quant_mode="mxfp4",
        )
        expected = compute_reference_moe_mxfp4_w4a4(
            tensors["x_bf16"],
            tensors["w1_weight_bf16"],
            tensors["w2_weight_bf16"],
            tensors["token_selected_experts"],
            tensors["token_final_scales"],
            num_experts=num_experts,
            top_k=top_k,
            intermediate_size=intermediate_size,
        )

        passed, percent_within, atol = check_accuracy(actual, expected)
        assert passed, (
            f"MXFP4 static: {percent_within * 100:.2f}% within tolerance "
            f"(atol={atol:.4f})"
        )

    def test_mxfp4_intermediate_padding_accuracy(self):
        """MXFP4 weight scales must remain valid across gate/up tile padding."""
        from flashinfer import b12x_fused_moe

        num_tokens = 32
        hidden_size, intermediate_size = 256, 192
        num_experts, top_k = 4, 2
        tensors = create_b12x_mxfp4_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=top_k,
            seed=2028,
        )
        actual = b12x_fused_moe(
            x=tensors["x_bf16"],
            w1_weight=tensors["w1_weight"],
            w1_weight_sf=tensors["w1_weight_sf"],
            w1_alpha=tensors["w1_alpha"],
            fc2_input_scale=None,
            w2_weight=tensors["w2_weight"],
            w2_weight_sf=tensors["w2_weight_sf"],
            w2_alpha=tensors["w2_alpha"],
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_experts=num_experts,
            top_k=top_k,
            quant_mode="mxfp4",
        )
        expected = compute_reference_moe_mxfp4_w4a4(
            tensors["x_bf16"],
            tensors["w1_weight_bf16"],
            tensors["w2_weight_bf16"],
            tensors["token_selected_experts"],
            tensors["token_final_scales"],
            num_experts=num_experts,
            top_k=top_k,
            intermediate_size=intermediate_size,
        )
        passed, percent_within, atol = check_accuracy(actual, expected)
        assert passed, (
            f"MXFP4 padded: {percent_within * 100:.2f}% within tolerance "
            f"(atol={atol:.4f})"
        )

    @pytest.mark.parametrize(
        ("num_tokens", "num_experts", "expected_backend", "expected_tile_m"),
        [
            (4, 8, "static", None),
            (321, 64, "dynamic", 16),
            (321, 32, "dynamic", 32),
            (321, 8, "dynamic", 64),
            (321, 4, "dynamic", 128),
        ],
    )
    @pytest.mark.parametrize("intermediate_size", [32, 160, 192, 224, 256, 320, 704])
    def test_mxfp4_micro_and_dynamic_accuracy(
        self,
        num_tokens: int,
        intermediate_size: int,
        num_experts: int,
        expected_backend: str,
        expected_tile_m: int | None,
        monkeypatch,
    ):
        """MXFP4 covers MMA micro and every dynamic tile-M variant."""
        from flashinfer import b12x_fused_moe
        from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_dispatch

        def reject_direct_micro(*args, **kwargs):
            raise AssertionError("MXFP4 must not enter the NVFP4 direct-micro path")

        monkeypatch.setattr(
            moe_dispatch, "_get_direct_micro_kernel", reject_direct_micro
        )
        select_sm120_moe_backend = moe_dispatch.select_sm120_moe_backend

        hidden_size = 256
        top_k = 2
        assert (
            select_sm120_moe_backend(
                num_tokens=num_tokens, num_topk=top_k, quant_mode="mxfp4"
            )
            == expected_backend
        )
        if expected_tile_m is not None:
            assert (
                moe_dispatch._select_dynamic_tile_m(num_tokens * top_k, num_experts)
                == expected_tile_m
            )
        tensors = create_b12x_mxfp4_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=top_k,
            seed=43 + num_tokens,
        )

        actual = b12x_fused_moe(
            x=tensors["x_bf16"],
            w1_weight=tensors["w1_weight"],
            w1_weight_sf=tensors["w1_weight_sf"],
            w1_alpha=tensors["w1_alpha"],
            fc2_input_scale=tensors["fc2_input_scale"],
            w2_weight=tensors["w2_weight"],
            w2_weight_sf=tensors["w2_weight_sf"],
            w2_alpha=tensors["w2_alpha"],
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_experts=num_experts,
            top_k=top_k,
            quant_mode="mxfp4",
        )
        expected = compute_reference_moe_mxfp4_w4a4(
            tensors["x_bf16"],
            tensors["w1_weight_bf16"],
            tensors["w2_weight_bf16"],
            tensors["token_selected_experts"],
            tensors["token_final_scales"],
            num_experts=num_experts,
            top_k=top_k,
            intermediate_size=intermediate_size,
        )
        passed, percent_within, atol = check_accuracy(actual, expected)
        assert passed, (
            f"MXFP4 {expected_backend}: {percent_within * 100:.2f}% within "
            f"tolerance (atol={atol:.4f})"
        )
        rel_l2 = (
            actual.float() - expected.float()
        ).norm() / expected.float().norm().clamp_min(1e-12)
        assert rel_l2 < 0.35, f"MXFP4 relative L2 {rel_l2.item():.4f}"

    @pytest.mark.parametrize(
        "hidden_size,intermediate_size", [(256, 512), (1024, 2048)]
    )
    @pytest.mark.parametrize("top_k", [1, 2, 8])
    @pytest.mark.parametrize("num_tokens", [128, 515, 1024])
    @pytest.mark.parametrize("num_experts", [256, 384])
    def test_numerical_accuracy(
        self,
        num_tokens: int,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int,
    ):
        """Accuracy test for b12x functional API across configurations."""
        from flashinfer import b12x_fused_moe

        num_local_experts = num_experts

        tensors = create_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_local_experts,
            top_k=top_k,
        )

        result = b12x_fused_moe(
            x=tensors["x_bf16"],
            w1_weight=tensors["w1_weight"],
            w1_weight_sf=tensors["w1_weight_sf"],
            w1_alpha=tensors["w1_alpha"],
            fc2_input_scale=tensors["fc2_input_scale"],
            w2_weight=tensors["w2_weight"],
            w2_weight_sf=tensors["w2_weight_sf"],
            w2_alpha=tensors["w2_alpha"],
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_experts=num_experts,
            top_k=top_k,
            num_local_experts=num_local_experts,
        )

        assert result.shape == (num_tokens, hidden_size)
        assert result.dtype == torch.bfloat16
        assert not torch.isnan(result).any()
        assert not torch.isinf(result).any()

        ref_output = compute_reference_moe_fp4(
            hidden_states=tensors["x_bf16"].float().cuda(),
            gemm1_weights=tensors["w1_weight_bf16"].float().cuda(),
            gemm2_weights=tensors["w2_weight_bf16"].float().cuda(),
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_tokens=num_tokens,
            num_experts=num_local_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            fc2_input_scale=tensors["fc2_input_scale"],
        )

        passed, percent_within, atol = check_accuracy(result, ref_output)
        assert passed, (
            f"Only {percent_within * 100:.2f}% within tolerance (atol={atol:.4f})"
        )

    def test_input_global_scale_decouples_weight_alpha(self):
        """input_global_scale lets w1_alpha carry an exact fp32 weight scale.

        Exact scale_2 as alpha must beat baking scale_2 into the e4m3 block
        scales (both against a reference on dequantized fp4 weights, so the
        shared weight-quant error cancels).  Also checks the internal fold
        with a non-unit scale and that omitting the argument reproduces the
        legacy dual-use.
        """
        from flashinfer import b12x_fused_moe
        from flashinfer.fp4_quantization import fp4_quantize
        from flashinfer.cute_dsl.utils import convert_sf_to_mma_layout

        torch.manual_seed(7)
        device = "cuda"
        num_tokens, hidden_size, intermediate_size = 128, 256, 512
        num_experts, top_k = 256, 2
        sf_vec_size = 16

        # Unit-scale input keeps activation scale bytes out of the subnormal
        # range, isolating the weight side.
        x_bf16 = torch.randn(
            num_tokens, hidden_size, dtype=torch.bfloat16, device=device
        )
        router = torch.randn(num_tokens, num_experts, device=device)
        weights, ids = torch.topk(F.softmax(router, dim=1, dtype=torch.float), top_k)
        weights = (weights / weights.sum(-1, keepdim=True)).float()
        ids = ids.to(torch.int32)

        w1_bf16 = (
            torch.randn(
                num_experts,
                2 * intermediate_size,
                hidden_size,
                dtype=torch.bfloat16,
                device=device,
            )
            / 10
        )
        w2_bf16 = (
            torch.randn(
                num_experts,
                hidden_size,
                intermediate_size,
                dtype=torch.bfloat16,
                device=device,
            )
            / 10
        )
        amax = max(w1_bf16.abs().max().item(), w2_bf16.abs().max().item())
        scale_2 = torch.full(
            (num_experts,), amax / (448.0 * 6.0), device=device, dtype=torch.float32
        )

        def quant_ckpt_style(w, m, k):
            # modelopt encoding: quantize with gs=1/scale_2 so payload x
            # block_scale ~= W/scale_2; scale_2 is applied outside as alpha.
            q, sf = fp4_quantize(
                w.reshape(num_experts * m, k),
                global_scale=(1.0 / scale_2[:1]),
                sf_vec_size=sf_vec_size,
                is_sf_swizzled_layout=True,
            )
            sf_mma = convert_sf_to_mma_layout(
                sf, m=m, k=k, num_groups=num_experts, sf_vec_size=sf_vec_size
            )
            return q.reshape(num_experts, m, k // 2), sf_mma

        w1_q, w1_sf = quant_ckpt_style(w1_bf16, 2 * intermediate_size, hidden_size)
        w2_q, w2_sf = quant_ckpt_style(w2_bf16, hidden_size, intermediate_size)
        ones = torch.ones(num_experts, device=device, dtype=torch.float32)
        fc2_scale = torch.tensor([1.0], device=device, dtype=torch.float32)

        def run(w1_sf_, w2_sf_, alpha, input_gs):
            return b12x_fused_moe(
                x=x_bf16,
                w1_weight=w1_q,
                w1_weight_sf=w1_sf_,
                w1_alpha=alpha,
                fc2_input_scale=fc2_scale,
                input_global_scale=input_gs,
                w2_weight=w2_q,
                w2_weight_sf=w2_sf_,
                w2_alpha=alpha,
                token_selected_experts=ids,
                token_final_scales=weights,
                num_experts=num_experts,
                top_k=top_k,
                num_local_experts=num_experts,
            ).float()

        # Reference on dequantized fp4 weights: both kernel paths share the
        # weight-quant error, isolating the baking error.
        w1_deq = quant_dequant_fp4_reference(
            w1_bf16.reshape(num_experts * 2 * intermediate_size, hidden_size),
            (1.0 / scale_2[:1]),
        ).reshape(num_experts, 2 * intermediate_size, hidden_size)
        w2_deq = quant_dequant_fp4_reference(
            w2_bf16.reshape(num_experts * hidden_size, intermediate_size),
            (1.0 / scale_2[:1]),
        ).reshape(num_experts, hidden_size, intermediate_size)

        ref = compute_reference_moe_fp4(
            hidden_states=x_bf16.float(),
            gemm1_weights=w1_deq,
            gemm2_weights=w2_deq,
            token_selected_experts=ids,
            token_final_scales=weights,
            num_tokens=num_tokens,
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            fc2_input_scale=fc2_scale,
        )

        # Decoupled path: exact fp32 scale_2 as alpha, unit input-quant scale.
        out_exact = run(w1_sf, w2_sf, scale_2, ones)
        passed, percent_within, atol = check_accuracy(out_exact, ref)
        assert passed, (
            f"decoupled path: only {percent_within * 100:.2f}% within "
            f"tolerance (atol={atol:.4f})"
        )

        # A non-unit scale must not change the output magnitude (it would be
        # 2x off without the internal fold).
        half = torch.full_like(ones, 0.5)
        out_half_gs = run(w1_sf, w2_sf, scale_2, half)
        passed, percent_within, atol = check_accuracy(out_half_gs, ref)
        assert passed, (
            f"non-unit input_global_scale: only {percent_within * 100:.2f}% "
            f"within tolerance (atol={atol:.4f})"
        )

        # Wrapper path folds once and caches the product across calls.
        from flashinfer import B12xMoEWrapper

        moe = B12xMoEWrapper(
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            use_cuda_graph=False,
        )

        def run_wrapper():
            return moe.run(
                x=x_bf16,
                w1_weight=w1_q,
                w1_weight_sf=w1_sf,
                w1_alpha=scale_2,
                fc2_input_scale=fc2_scale,
                input_global_scale=half,
                w2_weight=w2_q,
                w2_weight_sf=w2_sf,
                w2_alpha=scale_2,
                token_selected_experts=ids,
                token_final_scales=weights,
            ).float()

        wrapped1 = run_wrapper()
        folded = moe._folded_w1_alpha
        wrapped2 = run_wrapper()
        assert moe._folded_w1_alpha is folded, "folded alpha was not reused"
        wrapper_noise = (wrapped1 - wrapped2).abs().max().item()
        wrapper_diff = (wrapped1 - out_half_gs).abs().max().item()
        assert wrapper_diff <= max(3.0 * wrapper_noise, 2e-3), (
            f"wrapper fold diverged from functional fold: "
            f"diff={wrapper_diff:.3e} noise={wrapper_noise:.3e}"
        )

        # Baked encoding (the workaround input_global_scale replaces): scale_2
        # multiplied into the e4m3 block scales, alpha = 1.
        w1_sf_baked = (w1_sf.float() * scale_2[0]).to(torch.float8_e4m3fn)
        w2_sf_baked = (w2_sf.float() * scale_2[0]).to(torch.float8_e4m3fn)
        out_baked = run(w1_sf_baked, w2_sf_baked, ones, None)
        relf_exact = ((out_exact - ref).norm() / ref.norm()).item()
        relf_baked = ((out_baked - ref).norm() / ref.norm()).item()
        assert relf_baked > 2.0 * relf_exact, (
            f"baked block scales should be measurably worse: "
            f"exact={relf_exact:.4f} baked={relf_baked:.4f}"
        )

        # Back-compat: omitting input_global_scale must reproduce the dual-use
        # behavior within the bf16 atomic scatter-combine noise.
        out_legacy = run(w1_sf, w2_sf, ones, None)
        out_legacy2 = run(w1_sf, w2_sf, ones, None)
        out_explicit = run(w1_sf, w2_sf, ones, ones)
        noise = (out_legacy - out_legacy2).abs().max().item()
        diff = (out_legacy - out_explicit).abs().max().item()
        assert diff <= max(3.0 * noise, 2e-3), (
            f"explicit input_global_scale=w1_alpha diverged from legacy "
            f"dual-use: diff={diff:.3e} noise={noise:.3e}"
        )

    @pytest.mark.parametrize(
        "activation", ["silu", "gelu_tanh", "swigluoai_uninterleave"]
    )
    @pytest.mark.parametrize("num_tokens", [8, 128, 515])
    def test_activation_accuracy(self, activation: str, num_tokens: int):
        """Accuracy of each gated activation: SwiGLU, GeGLU and SwiGLU-OAI.

        Num tokens chosen to trigger the micro, static and dynamic backends to ensure
        that all three backends are tested.
        """
        from flashinfer import b12x_fused_moe

        hidden_size, intermediate_size = 1536, 768
        num_experts, top_k = 8, 2
        swiglu_limit = (
            7.0 if activation == "swigluoai_uninterleave" else None
        )  # Minimax-M3 clamp limit
        tensors = create_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=top_k,
        )
        if num_tokens == 128:
            # Reproduce the route distribution that used to overlap packed-A.
            tensors["token_selected_experts"][:, 0].fill_(0)
            tensors["token_selected_experts"][:, 1].fill_(1)
        result = b12x_fused_moe(
            x=tensors["x_bf16"],
            w1_weight=tensors["w1_weight"],
            w1_weight_sf=tensors["w1_weight_sf"],
            w1_alpha=tensors["w1_alpha"],
            fc2_input_scale=tensors["fc2_input_scale"],
            w2_weight=tensors["w2_weight"],
            w2_weight_sf=tensors["w2_weight_sf"],
            w2_alpha=tensors["w2_alpha"],
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_experts=num_experts,
            top_k=top_k,
            num_local_experts=num_experts,
            activation=activation,
            swiglu_limit=swiglu_limit,
        )
        assert not torch.isnan(result).any() and not torch.isinf(result).any()
        ref_output = compute_reference_moe_fp4(
            hidden_states=tensors["x_bf16"].float().cuda(),
            gemm1_weights=tensors["w1_weight_bf16"].float().cuda(),
            gemm2_weights=tensors["w2_weight_bf16"].float().cuda(),
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_tokens=num_tokens,
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            fc2_input_scale=tensors["fc2_input_scale"],
            activation=activation,
            swiglu_limit=swiglu_limit,
        )
        passed, percent_within, atol = check_accuracy(result, ref_output)
        assert passed, f"Only {percent_within * 100:.2f}% within tol (atol={atol:.4f})"

    @pytest.mark.parametrize(
        "activation", ["silu", "gelu_tanh", "swigluoai_uninterleave"]
    )
    @pytest.mark.parametrize("intermediate_size", [640, 704])
    @pytest.mark.parametrize("num_tokens", [8, 128, 2048])
    def test_intermediate_padding_matches_selected_backend(
        self, activation: str, intermediate_size: int, num_tokens: int
    ):
        """Odd N128 counts stay correct across static and dynamic dispatch."""
        from flashinfer import b12x_fused_moe

        hidden_size = 512
        num_experts, top_k = 8, 2
        swiglu_limit = 7.0 if activation == "swigluoai_uninterleave" else None
        tensors = create_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=top_k,
        )
        result = b12x_fused_moe(
            x=tensors["x_bf16"],
            w1_weight=tensors["w1_weight"],
            w1_weight_sf=tensors["w1_weight_sf"],
            w1_alpha=tensors["w1_alpha"],
            fc2_input_scale=tensors["fc2_input_scale"],
            w2_weight=tensors["w2_weight"],
            w2_weight_sf=tensors["w2_weight_sf"],
            w2_alpha=tensors["w2_alpha"],
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_experts=num_experts,
            top_k=top_k,
            num_local_experts=num_experts,
            activation=activation,
            swiglu_limit=swiglu_limit,
        )
        assert result.shape == (num_tokens, hidden_size)
        assert not torch.isnan(result).any() and not torch.isinf(result).any()
        ref_output = compute_reference_moe_fp4(
            hidden_states=tensors["x_bf16"].float().cuda(),
            gemm1_weights=tensors["w1_weight_bf16"].float().cuda(),
            gemm2_weights=tensors["w2_weight_bf16"].float().cuda(),
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_tokens=num_tokens,
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            fc2_input_scale=tensors["fc2_input_scale"],
            activation=activation,
            swiglu_limit=swiglu_limit,
        )
        passed, percent_within, atol = check_accuracy(result, ref_output)
        assert passed, f"Only {percent_within * 100:.2f}% within tol (atol={atol:.4f})"

    @pytest.mark.parametrize(
        ("backend", "num_tokens"),
        [(None, 4), ("micro", 4), ("static", 64), ("dynamic", 256)],
    )
    @pytest.mark.parametrize("activation", ["silu", "relu2"])
    @pytest.mark.parametrize(
        "intermediate_size",
        [16, 32, 64, 80, 96, 128, 144, 160, 224, 256, 320, 384, 704],
    )
    def test_unaligned_intermediate_matches_reference(
        self,
        backend: str | None,
        num_tokens: int,
        activation: str,
        intermediate_size: int,
        monkeypatch,
    ):
        """Branch tails and TMA-stride fallbacks preserve both activations."""
        from flashinfer import b12x_fused_moe
        from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_dispatch

        hidden_size = 256
        num_experts, top_k = 8, 2
        monkeypatch.setattr(moe_dispatch, "_FORCED_BACKEND", backend)
        gated = activation == "silu"
        tensors = (create_moe_tensors if gated else create_relu2_moe_tensors)(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=top_k,
            vary_block_scales=True,
        )
        result = b12x_fused_moe(
            x=tensors["x_bf16"],
            w1_weight=tensors["w1_weight"],
            w1_weight_sf=tensors["w1_weight_sf"],
            w1_alpha=tensors["w1_alpha"],
            fc2_input_scale=tensors["fc2_input_scale"],
            w2_weight=tensors["w2_weight"],
            w2_weight_sf=tensors["w2_weight_sf"],
            w2_alpha=tensors["w2_alpha"],
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_experts=num_experts,
            top_k=top_k,
            num_local_experts=num_experts,
            activation=activation,
        )
        assert not torch.isnan(result).any() and not torch.isinf(result).any()
        reference_inputs = dict(
            hidden_states=tensors["x_bf16"].float().cuda(),
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_tokens=num_tokens,
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            fc2_input_scale=tensors["fc2_input_scale"],
        )
        if gated:
            ref_output = compute_reference_moe_fp4(
                gemm1_weights=tensors["w1_weight_bf16"].float().cuda(),
                gemm2_weights=tensors["w2_weight_bf16"].float().cuda(),
                **reference_inputs,
            )
        else:
            ref_output = compute_reference_moe_relu2(
                fc1_weights=tensors["w1_weight_bf16"].float().cuda(),
                fc2_weights=tensors["w2_weight_bf16"].float().cuda(),
                **reference_inputs,
            )
        passed, percent_within, atol = check_accuracy(result, ref_output)
        assert passed, f"Only {percent_within * 100:.2f}% within tol (atol={atol:.4f})"
        rel_l2 = (
            result.float() - ref_output.float()
        ).norm() / ref_output.float().norm().clamp_min(1e-12)
        assert rel_l2 < 0.35, f"relative L2 {rel_l2.item():.4f} exceeds 0.35"

    def test_activation_precision_api_validation(self):
        """W4A4 requires fc2_input_scale; W4A16 tolerates it."""
        from flashinfer import b12x_fused_moe

        num_tokens, hidden_size, intermediate_size = 4, 256, 512
        num_experts, top_k = 256, 2
        tensors = create_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=top_k,
        )
        kwargs = dict(
            x=tensors["x_bf16"],
            w1_weight=tensors["w1_weight"],
            w1_weight_sf=tensors["w1_weight_sf"],
            w1_alpha=tensors["w1_alpha"],
            w2_weight=tensors["w2_weight"],
            w2_weight_sf=tensors["w2_weight_sf"],
            w2_alpha=tensors["w2_alpha"],
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_experts=num_experts,
            top_k=top_k,
        )

        with pytest.raises(ValueError, match="fc2_input_scale is required"):
            b12x_fused_moe(**kwargs)

        result = b12x_fused_moe(**kwargs, activation_precision="bf16")
        assert result.shape == (num_tokens, hidden_size)

        result = b12x_fused_moe(
            **kwargs,
            fc2_input_scale=tensors["fc2_input_scale"],
            quant_mode="w4a16",
        )
        assert result.shape == (num_tokens, hidden_size)

    @pytest.mark.parametrize("num_tokens", [64, 384])
    def test_w4a16_functional_accuracy(self, num_tokens: int):
        """Accuracy test for the W4A16 activation path."""
        from flashinfer import b12x_fused_moe

        hidden_size, intermediate_size = 256, 512
        num_experts, top_k = 256, 2
        tensors = create_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=top_k,
            seed=123,
        )

        result = b12x_fused_moe(
            x=tensors["x_bf16"],
            w1_weight=tensors["w1_weight"],
            w1_weight_sf=tensors["w1_weight_sf"],
            w1_alpha=tensors["w1_alpha"],
            w2_weight=tensors["w2_weight"],
            w2_weight_sf=tensors["w2_weight_sf"],
            w2_alpha=tensors["w2_alpha"],
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_experts=num_experts,
            top_k=top_k,
            quant_mode="w4a16",
        )

        ref_output = compute_reference_moe_fp4(
            hidden_states=tensors["x_bf16"].float().cuda(),
            gemm1_weights=tensors["w1_weight_bf16"].float().cuda(),
            gemm2_weights=tensors["w2_weight_bf16"].float().cuda(),
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_tokens=num_tokens,
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            fc2_input_scale=None,
        )

        passed, percent_within, atol = check_accuracy(result, ref_output)
        assert passed, (
            f"W4A16: {percent_within * 100:.2f}% within tolerance "
            f"(atol={atol:.4f}, tokens={num_tokens})"
        )

    def test_w4a16_static_accuracy_intermediate_not_128_aligned(self):
        """W4A16 must handle n=64 mod 128 without crossing gate/up tiles."""
        from flashinfer import b12x_fused_moe

        num_tokens, hidden_size, intermediate_size = 32, 256, 192
        num_experts, top_k = 256, 2
        tensors = create_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=top_k,
            seed=789,
        )

        result = b12x_fused_moe(
            x=tensors["x_bf16"],
            w1_weight=tensors["w1_weight"],
            w1_weight_sf=tensors["w1_weight_sf"],
            w1_alpha=tensors["w1_alpha"],
            w2_weight=tensors["w2_weight"],
            w2_weight_sf=tensors["w2_weight_sf"],
            w2_alpha=tensors["w2_alpha"],
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_experts=num_experts,
            top_k=top_k,
            quant_mode="w4a16",
        )

        ref_output = compute_reference_moe_fp4(
            hidden_states=tensors["x_bf16"].float().cuda(),
            gemm1_weights=tensors["w1_weight_bf16"].float().cuda(),
            gemm2_weights=tensors["w2_weight_bf16"].float().cuda(),
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_tokens=num_tokens,
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            fc2_input_scale=None,
        )

        passed, percent_within, atol = check_accuracy(result, ref_output)
        assert passed, (
            f"W4A16 n=192: {percent_within * 100:.2f}% within "
            f"tolerance (atol={atol:.4f})"
        )

    def test_w4a16_dynamic_accuracy_with_wide_scale_tile(self):
        """Exercise W4A16 scale loads when a row spans two scale words."""
        from flashinfer import b12x_fused_moe
        from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_dispatch

        moe_dispatch._DYNAMIC_KERNEL_CACHE.clear()
        moe_dispatch._WORKSPACE_CACHE.clear()

        num_tokens, hidden_size, intermediate_size = 384, 256, 512
        num_experts, top_k = 256, 2
        tensors = create_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=top_k,
            seed=123,
        )

        try:
            result = b12x_fused_moe(
                x=tensors["x_bf16"],
                w1_weight=tensors["w1_weight"],
                w1_weight_sf=tensors["w1_weight_sf"],
                w1_alpha=tensors["w1_alpha"],
                w2_weight=tensors["w2_weight"],
                w2_weight_sf=tensors["w2_weight_sf"],
                w2_alpha=tensors["w2_alpha"],
                token_selected_experts=tensors["token_selected_experts"],
                token_final_scales=tensors["token_final_scales"],
                num_experts=num_experts,
                top_k=top_k,
                quant_mode="w4a16",
            )
        finally:
            moe_dispatch._DYNAMIC_KERNEL_CACHE.clear()
            moe_dispatch._WORKSPACE_CACHE.clear()

        ref_output = compute_reference_moe_fp4(
            hidden_states=tensors["x_bf16"].float().cuda(),
            gemm1_weights=tensors["w1_weight_bf16"].float().cuda(),
            gemm2_weights=tensors["w2_weight_bf16"].float().cuda(),
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_tokens=num_tokens,
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            fc2_input_scale=None,
        )

        passed, percent_within, atol = check_accuracy(result, ref_output)
        assert passed, (
            f"W4A16 wide scale tile: {percent_within * 100:.2f}% within "
            f"tolerance (atol={atol:.4f})"
        )

    @pytest.mark.parametrize("num_tokens", [64, 384])
    def test_w4a16_is_more_accurate_than_w4a4(self, num_tokens: int):
        """W4A16 should be closer than W4A4 to the BF16-activation reference."""
        from flashinfer import b12x_fused_moe

        hidden_size, intermediate_size = 256, 512
        num_experts, top_k = 256, 2
        tensors = create_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=top_k,
            seed=123,
        )
        kwargs = dict(
            x=tensors["x_bf16"],
            w1_weight=tensors["w1_weight"],
            w1_weight_sf=tensors["w1_weight_sf"],
            w1_alpha=tensors["w1_alpha"],
            fc2_input_scale=tensors["fc2_input_scale"],
            w2_weight=tensors["w2_weight"],
            w2_weight_sf=tensors["w2_weight_sf"],
            w2_alpha=tensors["w2_alpha"],
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_experts=num_experts,
            top_k=top_k,
        )

        a4_result = b12x_fused_moe(**kwargs, quant_mode="nvfp4")
        a16_result = b12x_fused_moe(**kwargs, quant_mode="w4a16")
        ref_output = compute_reference_moe_fp4(
            hidden_states=tensors["x_bf16"].float().cuda(),
            gemm1_weights=tensors["w1_weight_bf16"].float().cuda(),
            gemm2_weights=tensors["w2_weight_bf16"].float().cuda(),
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_tokens=num_tokens,
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            fc2_input_scale=None,
        )

        a4_error = (a4_result.float() - ref_output).abs()
        a16_error = (a16_result.float() - ref_output).abs()
        a4_mae = a4_error.mean()
        a16_mae = a16_error.mean()
        a4_mse = a4_error.square().mean()
        a16_mse = a16_error.square().mean()

        assert a16_mae < 0.75 * a4_mae, (
            f"W4A16 MAE should be lower than W4A4 for tokens={num_tokens}: "
            f"a16={a16_mae.item():.6f}, a4={a4_mae.item():.6f}"
        )
        assert a16_mse < 0.5 * a4_mse, (
            f"W4A16 MSE should be lower than W4A4 for tokens={num_tokens}: "
            f"a16={a16_mse.item():.6f}, a4={a4_mse.item():.6f}"
        )

    def test_dynamic_tile_ladder_reengages_after_large_call(self, monkeypatch):
        """A cached large dynamic workspace must not pin later small calls to
        the 128 M-tile: each tile band keeps its own cached workspace, and the
        kernel build reads the tile from the workspace it runs with."""
        from flashinfer import b12x_fused_moe
        from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_dispatch

        monkeypatch.setattr(moe_dispatch, "_FORCED_BACKEND", "dynamic")

        hidden_size, intermediate_size = 256, 512
        num_experts, top_k = 8, 2
        # routed_rows = 1024 >= 96 * 8 selects the 128 tile; 16 < 15 * 8
        # selects the 16 tile.
        large_tokens, small_tokens = 512, 8

        def run(num_tokens: int) -> None:
            tensors = create_moe_tensors(
                num_tokens=num_tokens,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                num_experts=num_experts,
                num_local_experts=num_experts,
                top_k=top_k,
            )
            result = b12x_fused_moe(
                x=tensors["x_bf16"],
                w1_weight=tensors["w1_weight"],
                w1_weight_sf=tensors["w1_weight_sf"],
                w1_alpha=tensors["w1_alpha"],
                fc2_input_scale=tensors["fc2_input_scale"],
                w2_weight=tensors["w2_weight"],
                w2_weight_sf=tensors["w2_weight_sf"],
                w2_alpha=tensors["w2_alpha"],
                token_selected_experts=tensors["token_selected_experts"],
                token_final_scales=tensors["token_final_scales"],
                num_experts=num_experts,
                top_k=top_k,
            )
            ref_output = compute_reference_moe_fp4(
                hidden_states=tensors["x_bf16"].float().cuda(),
                gemm1_weights=tensors["w1_weight_bf16"].float().cuda(),
                gemm2_weights=tensors["w2_weight_bf16"].float().cuda(),
                token_selected_experts=tensors["token_selected_experts"],
                token_final_scales=tensors["token_final_scales"],
                num_tokens=num_tokens,
                num_experts=num_experts,
                top_k=top_k,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                fc2_input_scale=tensors["fc2_input_scale"],
            )
            passed, percent_within, atol = check_accuracy(result, ref_output)
            assert passed, (
                f"Dynamic tile ladder: {percent_within * 100:.2f}% within "
                f"tolerance (atol={atol:.4f}, tokens={num_tokens})"
            )

        def cached_workspace(num_tokens: int):
            return moe_dispatch._get_cached_workspace(
                backend="dynamic",
                state_E=num_experts,
                weight_E=num_experts,
                routed_rows=num_tokens * top_k,
                k=hidden_size,
                n=intermediate_size,
                num_topk=top_k,
                device=torch.device("cuda", torch.cuda.current_device()),
            )

        run(large_tokens)
        ws_large = cached_workspace(large_tokens)
        assert ws_large.tile_m == 128

        run(small_tokens)
        ws_small = cached_workspace(small_tokens)
        assert ws_small is not ws_large
        assert ws_small.tile_m == 16


# =============================================================================
# Test Class: Wrapper API (B12xMoEWrapper)
# =============================================================================


@cute_dsl_available
@sm120_required
@cuda_13_required
class TestB12xWrapper:
    """Tests for the wrapper API: B12xMoEWrapper."""

    def test_mxfp4_wrapper_cuda_graph_accuracy(self):
        """MXFP4 dynamic workspace must be capture-safe and replay accurately."""
        from flashinfer import B12xMoEWrapper

        num_tokens = 321
        hidden_size = intermediate_size = 256
        num_experts, top_k = 8, 2
        tensors = create_b12x_mxfp4_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=top_k,
            seed=2027,
        )
        moe = B12xMoEWrapper(
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            use_cuda_graph=True,
            max_num_tokens=num_tokens,
            quant_mode="mxfp4",
        )
        kwargs = {
            "x": tensors["x_bf16"],
            "w1_weight": tensors["w1_weight"],
            "w1_weight_sf": tensors["w1_weight_sf"],
            "w1_alpha": tensors["w1_alpha"],
            "fc2_input_scale": None,
            "w2_weight": tensors["w2_weight"],
            "w2_weight_sf": tensors["w2_weight_sf"],
            "w2_alpha": tensors["w2_alpha"],
            "token_selected_experts": tensors["token_selected_experts"],
            "token_final_scales": tensors["token_final_scales"],
        }

        moe.run(**kwargs)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = moe.run(**kwargs)
        graph.replay()
        torch.cuda.synchronize()

        expected = compute_reference_moe_mxfp4_w4a4(
            tensors["x_bf16"],
            tensors["w1_weight_bf16"],
            tensors["w2_weight_bf16"],
            tensors["token_selected_experts"],
            tensors["token_final_scales"],
            num_experts=num_experts,
            top_k=top_k,
            intermediate_size=intermediate_size,
        )
        passed, percent_within, atol = check_accuracy(actual, expected)
        assert passed, (
            f"MXFP4 CUDA Graph: {percent_within * 100:.2f}% within tolerance "
            f"(atol={atol:.4f})"
        )

    @pytest.mark.parametrize(
        "activation", ["silu", "gelu_tanh", "swigluoai_uninterleave"]
    )
    def test_wrapper_intermediate_not_128_aligned(self, activation: str):
        """Wrapper transparently pads a non-128-aligned intermediate size
        (Gemma-4's 704), caching the padded weights across calls."""
        from flashinfer import B12xMoEWrapper

        num_tokens, hidden_size, intermediate_size = 128, 512, 704
        num_experts, top_k = 8, 2
        swiglu_limit = 7.0 if activation == "swigluoai_uninterleave" else None
        tensors = create_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=top_k,
        )
        moe = B12xMoEWrapper(
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            use_cuda_graph=False,
            activation=activation,
            swiglu_limit=swiglu_limit,
        )
        result = moe.run(
            x=tensors["x_bf16"],
            w1_weight=tensors["w1_weight"],
            w1_weight_sf=tensors["w1_weight_sf"],
            w1_alpha=tensors["w1_alpha"],
            fc2_input_scale=tensors["fc2_input_scale"],
            w2_weight=tensors["w2_weight"],
            w2_weight_sf=tensors["w2_weight_sf"],
            w2_alpha=tensors["w2_alpha"],
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
        )
        assert result.shape == (num_tokens, hidden_size)
        assert not torch.isnan(result).any() and not torch.isinf(result).any()
        ref_output = compute_reference_moe_fp4(
            hidden_states=tensors["x_bf16"].float().cuda(),
            gemm1_weights=tensors["w1_weight_bf16"].float().cuda(),
            gemm2_weights=tensors["w2_weight_bf16"].float().cuda(),
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_tokens=num_tokens,
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            fc2_input_scale=tensors["fc2_input_scale"],
            activation=activation,
            swiglu_limit=swiglu_limit,
        )
        passed, percent_within, atol = check_accuracy(result, ref_output)
        assert passed, f"Only {percent_within * 100:.2f}% within tol (atol={atol:.4f})"

    @pytest.mark.parametrize("num_tokens", [128, 256, 512])
    @pytest.mark.parametrize("top_k", [2, 8])
    @pytest.mark.parametrize("num_experts", [256, 384])
    def test_wrapper_accuracy(self, num_tokens: int, top_k: int, num_experts: int):
        """Accuracy test for B12xMoEWrapper."""
        from flashinfer import B12xMoEWrapper

        hidden_size, intermediate_size = 256, 512

        tensors = create_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=top_k,
        )

        # Create wrapper WITHOUT CUDA graph
        moe = B12xMoEWrapper(
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            use_cuda_graph=False,
        )

        result = moe.run(
            x=tensors["x_bf16"],
            w1_weight=tensors["w1_weight"],
            w1_weight_sf=tensors["w1_weight_sf"],
            w1_alpha=tensors["w1_alpha"],
            fc2_input_scale=tensors["fc2_input_scale"],
            w2_weight=tensors["w2_weight"],
            w2_weight_sf=tensors["w2_weight_sf"],
            w2_alpha=tensors["w2_alpha"],
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
        )

        assert result.shape == (num_tokens, hidden_size)
        assert not torch.isnan(result).any()
        assert not torch.isinf(result).any()

        ref_output = compute_reference_moe_fp4(
            hidden_states=tensors["x_bf16"].float().cuda(),
            gemm1_weights=tensors["w1_weight_bf16"].float().cuda(),
            gemm2_weights=tensors["w2_weight_bf16"].float().cuda(),
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_tokens=num_tokens,
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            fc2_input_scale=tensors["fc2_input_scale"],
        )

        passed, percent_within, atol = check_accuracy(result, ref_output)
        assert passed, (
            f"Only {percent_within * 100:.2f}% within tolerance (atol={atol:.4f})"
        )

    def test_w4a16_wrapper_accuracy(self):
        """Accuracy test for B12xMoEWrapper with BF16 intermediates."""
        from flashinfer import B12xMoEWrapper

        num_tokens, hidden_size, intermediate_size = 64, 256, 512
        num_experts, top_k = 256, 2

        tensors = create_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=top_k,
            seed=321,
        )

        moe = B12xMoEWrapper(
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            quant_mode="w4a16",
            use_cuda_graph=False,
        )

        result = moe.run(
            x=tensors["x_bf16"],
            w1_weight=tensors["w1_weight"],
            w1_weight_sf=tensors["w1_weight_sf"],
            w1_alpha=tensors["w1_alpha"],
            fc2_input_scale=tensors["fc2_input_scale"],
            w2_weight=tensors["w2_weight"],
            w2_weight_sf=tensors["w2_weight_sf"],
            w2_alpha=tensors["w2_alpha"],
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
        )

        ref_output = compute_reference_moe_fp4(
            hidden_states=tensors["x_bf16"].float().cuda(),
            gemm1_weights=tensors["w1_weight_bf16"].float().cuda(),
            gemm2_weights=tensors["w2_weight_bf16"].float().cuda(),
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_tokens=num_tokens,
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            fc2_input_scale=None,
        )

        passed, percent_within, atol = check_accuracy(result, ref_output)
        assert passed, (
            f"W4A16 wrapper: {percent_within * 100:.2f}% within tolerance "
            f"(atol={atol:.4f})"
        )

    @pytest.mark.parametrize("num_tokens", [64, 128, 256])
    @pytest.mark.parametrize("num_experts", [256, 384])
    def test_wrapper_cuda_graph(self, num_tokens: int, num_experts: int):
        """Test B12xMoEWrapper with CUDA graph capture and replay."""
        from flashinfer import B12xMoEWrapper

        hidden_size, intermediate_size = 256, 512
        top_k = 2

        tensors = create_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=top_k,
        )

        # Create wrapper WITH CUDA graph
        moe = B12xMoEWrapper(
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            use_cuda_graph=True,
            max_num_tokens=num_tokens,
        )

        # Warmup
        for _ in range(3):
            moe.run(
                x=tensors["x_bf16"],
                w1_weight=tensors["w1_weight"],
                w1_weight_sf=tensors["w1_weight_sf"],
                w1_alpha=tensors["w1_alpha"],
                fc2_input_scale=tensors["fc2_input_scale"],
                w2_weight=tensors["w2_weight"],
                w2_weight_sf=tensors["w2_weight_sf"],
                w2_alpha=tensors["w2_alpha"],
                token_selected_experts=tensors["token_selected_experts"],
                token_final_scales=tensors["token_final_scales"],
            )
        torch.cuda.synchronize()

        # Capture CUDA graph
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            output = moe.run(
                x=tensors["x_bf16"],
                w1_weight=tensors["w1_weight"],
                w1_weight_sf=tensors["w1_weight_sf"],
                w1_alpha=tensors["w1_alpha"],
                fc2_input_scale=tensors["fc2_input_scale"],
                w2_weight=tensors["w2_weight"],
                w2_weight_sf=tensors["w2_weight_sf"],
                w2_alpha=tensors["w2_alpha"],
                token_selected_experts=tensors["token_selected_experts"],
                token_final_scales=tensors["token_final_scales"],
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

        # Test replay consistency (allow small numerical differences due to FP4 atomics)
        results = []
        for _ in range(3):
            g.replay()
            torch.cuda.synchronize()
            results.append(output.clone())

        # All replays should produce very similar results (small FP4 tolerance)
        for i in range(1, len(results)):
            max_diff = (results[0] - results[i]).abs().max().item()
            # FP4 atomics can have small non-determinism
            assert max_diff < 0.5, f"Replay {i} differs too much: max_diff={max_diff}"

        # Verify accuracy
        ref_output = compute_reference_moe_fp4(
            hidden_states=tensors["x_bf16"].float().cuda(),
            gemm1_weights=tensors["w1_weight_bf16"].float().cuda(),
            gemm2_weights=tensors["w2_weight_bf16"].float().cuda(),
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_tokens=num_tokens,
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            fc2_input_scale=tensors["fc2_input_scale"],
        )

        passed, percent_within, atol = check_accuracy(results[0], ref_output)
        assert passed, (
            f"CUDA graph accuracy: {percent_within * 100:.2f}% (atol={atol:.4f})"
        )


# =============================================================================
# Test Class: API Consistency
# =============================================================================


@cute_dsl_available
@sm120_required
@cuda_13_required
class TestB12xApiConsistency:
    """Tests verifying consistency between b12x functional and wrapper APIs."""

    def test_functional_vs_wrapper_output(self):
        """Verify b12x_fused_moe and B12xMoEWrapper produce the same output."""
        from flashinfer import B12xMoEWrapper, b12x_fused_moe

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

        common = dict(
            x=tensors["x_bf16"],
            w1_weight=tensors["w1_weight"],
            w1_weight_sf=tensors["w1_weight_sf"],
            w1_alpha=tensors["w1_alpha"],
            fc2_input_scale=tensors["fc2_input_scale"],
            w2_weight=tensors["w2_weight"],
            w2_weight_sf=tensors["w2_weight_sf"],
            w2_alpha=tensors["w2_alpha"],
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
        )

        def run_functional():
            return b12x_fused_moe(num_experts=num_experts, top_k=top_k, **common)

        moe = B12xMoEWrapper(
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            use_cuda_graph=False,
        )

        def run_wrapper():
            return moe.run(**common)

        result_functional = run_functional()
        result_wrapper = run_wrapper()

        # Both should produce valid outputs
        assert result_functional.shape == result_wrapper.shape
        assert not torch.isnan(result_functional).any()
        assert not torch.isnan(result_wrapper).any()

        # Both APIs run the same kernel on the same inputs, so any difference
        # is run-to-run atomic scatter noise. Bound it by measured rerun
        # noise, with a floor because a single noise sample can draw low.
        noise = max(
            (result_functional - run_functional()).abs().max().item(),
            (result_wrapper - run_wrapper()).abs().max().item(),
        )
        max_diff = (result_functional - result_wrapper).abs().max().item()
        assert max_diff <= max(3.0 * noise, 2e-3), (
            f"Max diff between APIs: {max_diff:.3e} (rerun noise {noise:.3e})"
        )


# =============================================================================
# Test Class: Micro Kernel (SM120-only, small decode batches)
# =============================================================================


@cute_dsl_available
@sm120_required
@cuda_13_required
class TestMicroKernel:
    """Tests for the micro kernel path (routed_rows <= 20-40).

    The micro kernel is selected automatically when routed_rows is small.
    These tests use num_tokens=1-4 to exercise the micro dispatch path,
    including the all_rows_unique fast path (num_tokens=1).
    """

    @pytest.mark.parametrize("num_tokens", [1, 2, 4])
    @pytest.mark.parametrize("top_k", [2, 8])
    @pytest.mark.parametrize("num_experts", [256])
    def test_micro_functional_accuracy(
        self, num_tokens: int, top_k: int, num_experts: int
    ):
        """Accuracy test for micro kernel via b12x functional API."""
        from flashinfer import b12x_fused_moe

        hidden_size, intermediate_size = 256, 512

        tensors = create_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=top_k,
        )

        result = b12x_fused_moe(
            x=tensors["x_bf16"],
            w1_weight=tensors["w1_weight"],
            w1_weight_sf=tensors["w1_weight_sf"],
            w1_alpha=tensors["w1_alpha"],
            fc2_input_scale=tensors["fc2_input_scale"],
            w2_weight=tensors["w2_weight"],
            w2_weight_sf=tensors["w2_weight_sf"],
            w2_alpha=tensors["w2_alpha"],
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_experts=num_experts,
            top_k=top_k,
        )

        assert result.shape == (num_tokens, hidden_size)
        assert not torch.isnan(result).any()
        assert not torch.isinf(result).any()

        ref_output = compute_reference_moe_fp4(
            hidden_states=tensors["x_bf16"].float().cuda(),
            gemm1_weights=tensors["w1_weight_bf16"].float().cuda(),
            gemm2_weights=tensors["w2_weight_bf16"].float().cuda(),
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_tokens=num_tokens,
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            fc2_input_scale=tensors["fc2_input_scale"],
        )

        passed, percent_within, atol = check_accuracy(result, ref_output)
        assert passed, (
            f"Micro kernel: {percent_within * 100:.2f}% within tolerance "
            f"(atol={atol:.4f}, tokens={num_tokens}, top_k={top_k})"
        )

    def test_micro_wrapper_accuracy(self):
        """Accuracy test for micro kernel via B12xMoEWrapper."""
        from flashinfer import B12xMoEWrapper

        num_tokens, hidden_size, intermediate_size = 2, 256, 512
        num_experts, top_k = 256, 2

        tensors = create_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=top_k,
        )

        moe = B12xMoEWrapper(
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            use_cuda_graph=False,
        )

        result = moe.run(
            x=tensors["x_bf16"],
            w1_weight=tensors["w1_weight"],
            w1_weight_sf=tensors["w1_weight_sf"],
            w1_alpha=tensors["w1_alpha"],
            fc2_input_scale=tensors["fc2_input_scale"],
            w2_weight=tensors["w2_weight"],
            w2_weight_sf=tensors["w2_weight_sf"],
            w2_alpha=tensors["w2_alpha"],
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
        )

        assert result.shape == (num_tokens, hidden_size)
        assert not torch.isnan(result).any()

        ref_output = compute_reference_moe_fp4(
            hidden_states=tensors["x_bf16"].float().cuda(),
            gemm1_weights=tensors["w1_weight_bf16"].float().cuda(),
            gemm2_weights=tensors["w2_weight_bf16"].float().cuda(),
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_tokens=num_tokens,
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            fc2_input_scale=tensors["fc2_input_scale"],
        )

        passed, percent_within, atol = check_accuracy(result, ref_output)
        assert passed, (
            f"Micro wrapper: {percent_within * 100:.2f}% within tolerance "
            f"(atol={atol:.4f})"
        )

    @pytest.mark.parametrize(
        "activation,num_tokens,top_k",
        [
            ("silu", 1, 2),
            ("silu", 2, 2),
            ("silu", 8, 2),
            ("silu", 1, 8),
            ("silu", 2, 8),
            ("silu", 8, 8),
            ("gelu_tanh", 1, 2),
            ("gelu_tanh", 8, 2),
            ("swigluoai_uninterleave", 1, 2),
            ("swigluoai_uninterleave", 8, 2),
        ],
    )
    def test_direct_micro_forced_accuracy(
        self, monkeypatch, activation: str, num_tokens: int, top_k: int
    ):
        """Accuracy of the forced direct micro backend on tiny decode shapes.

        The forced hook raises instead of falling back, so a pass means the
        direct micro kernel produced the result.
        """
        from flashinfer import b12x_fused_moe
        from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_dispatch

        monkeypatch.setattr(moe_dispatch, "_FORCED_BACKEND", "direct_micro")

        hidden_size, intermediate_size = 256, 512
        num_experts = 256
        swiglu_limit = 7.0 if activation == "swigluoai_uninterleave" else None

        tensors = create_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=top_k,
        )

        result = b12x_fused_moe(
            x=tensors["x_bf16"],
            w1_weight=tensors["w1_weight"],
            w1_weight_sf=tensors["w1_weight_sf"],
            w1_alpha=tensors["w1_alpha"],
            fc2_input_scale=tensors["fc2_input_scale"],
            w2_weight=tensors["w2_weight"],
            w2_weight_sf=tensors["w2_weight_sf"],
            w2_alpha=tensors["w2_alpha"],
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_experts=num_experts,
            top_k=top_k,
            activation=activation,
            swiglu_limit=swiglu_limit,
        )

        assert result.shape == (num_tokens, hidden_size)
        assert not torch.isnan(result).any()
        assert not torch.isinf(result).any()

        ref_output = compute_reference_moe_fp4(
            hidden_states=tensors["x_bf16"].float().cuda(),
            gemm1_weights=tensors["w1_weight_bf16"].float().cuda(),
            gemm2_weights=tensors["w2_weight_bf16"].float().cuda(),
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_tokens=num_tokens,
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            fc2_input_scale=tensors["fc2_input_scale"],
            activation=activation,
            swiglu_limit=swiglu_limit,
        )

        passed, percent_within, atol = check_accuracy(result, ref_output)
        assert passed, (
            f"Direct micro: {percent_within * 100:.2f}% within tolerance "
            f"(atol={atol:.4f}, act={activation}, tokens={num_tokens}, "
            f"top_k={top_k})"
        )

    @pytest.mark.parametrize("intermediate_size", [192, 320])
    @pytest.mark.parametrize(
        "activation", ["silu", "gelu_tanh", "swigluoai_uninterleave"]
    )
    @pytest.mark.parametrize(
        "num_tokens,hidden_size,top_k",
        [
            pytest.param(2, 256, 8, id="m2-control"),
            pytest.param(3, 2560, 10, id="m3-target"),
        ],
    )
    def test_few_token_direct_micro_chunk_accuracy(
        self, monkeypatch, intermediate_size, activation, num_tokens, hidden_size, top_k
    ):
        """Check chunk Q1 writers with padded and source-scale operands."""
        from flashinfer import B12xMoEWrapper
        from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_dispatch as md

        monkeypatch.setattr(md, "_FORCED_BACKEND", "direct_micro")
        num_experts = 64
        tensors = create_moe_tensors(
            num_tokens,
            hidden_size,
            intermediate_size,
            num_experts,
            num_experts,
            top_k,
            seed=2026,
        )
        swiglu_limit = 7.0 if activation == "swigluoai_uninterleave" else None
        wrapper = B12xMoEWrapper(
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            max_num_tokens=8,
            use_cuda_graph=True,
            activation=activation,
            swiglu_limit=swiglu_limit,
        )
        kwargs = {
            key: tensors[key]
            for key in (
                "w1_weight",
                "w1_weight_sf",
                "w1_alpha",
                "w2_weight",
                "w2_weight_sf",
                "w2_alpha",
                "fc2_input_scale",
                "token_selected_experts",
                "token_final_scales",
            )
        }
        kwargs["x"] = tensors["x_bf16"]
        actual = wrapper.run(**kwargs).clone()
        reference = compute_reference_moe_fp4(
            tensors["x_bf16"].float(),
            tensors["w1_weight_bf16"].float(),
            tensors["w2_weight_bf16"].float(),
            tensors["token_selected_experts"],
            tensors["token_final_scales"],
            num_tokens,
            num_experts,
            top_k,
            hidden_size,
            intermediate_size,
            fc2_input_scale=tensors["fc2_input_scale"],
            activation=activation,
            swiglu_limit=swiglu_limit,
        )
        assert torch.isfinite(actual).all()
        assert check_accuracy(actual, reference)[0]
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = wrapper.run(**kwargs)
        for _ in range(3):
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(captured, actual, rtol=0, atol=0)

    @pytest.mark.parametrize("num_tokens", [1, 2, 4])
    def test_w4a16_direct_micro_functional_accuracy(self, num_tokens: int):
        """Accuracy test for the W4A16 small-batch route-packing path."""
        from flashinfer import b12x_fused_moe

        hidden_size, intermediate_size = 512, 256
        num_experts, top_k = 64, 2

        tensors = create_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=top_k,
            seed=777,
        )

        result = b12x_fused_moe(
            x=tensors["x_bf16"],
            w1_weight=tensors["w1_weight"],
            w1_weight_sf=tensors["w1_weight_sf"],
            w1_alpha=tensors["w1_alpha"],
            fc2_input_scale=tensors["fc2_input_scale"],
            w2_weight=tensors["w2_weight"],
            w2_weight_sf=tensors["w2_weight_sf"],
            w2_alpha=tensors["w2_alpha"],
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_experts=num_experts,
            top_k=top_k,
            quant_mode="w4a16",
        )

        ref_output = compute_reference_moe_fp4(
            hidden_states=tensors["x_bf16"].float().cuda(),
            gemm1_weights=tensors["w1_weight_bf16"].float().cuda(),
            gemm2_weights=tensors["w2_weight_bf16"].float().cuda(),
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_tokens=num_tokens,
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            fc2_input_scale=None,
        )

        passed, percent_within, atol = check_accuracy(result, ref_output)
        assert passed, (
            f"W4A16 direct micro: {percent_within * 100:.2f}% within tolerance "
            f"(atol={atol:.4f}, tokens={num_tokens})"
        )

    def test_w4a16_direct_micro_wrapper_accuracy(self):
        """Accuracy test for W4A16 small-batch route-packing via B12xMoEWrapper."""
        from flashinfer import B12xMoEWrapper

        num_tokens, hidden_size, intermediate_size = 2, 512, 256
        num_experts, top_k = 64, 2

        tensors = create_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=top_k,
            seed=778,
        )

        moe = B12xMoEWrapper(
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            quant_mode="w4a16",
            use_cuda_graph=False,
        )

        result = moe.run(
            x=tensors["x_bf16"],
            w1_weight=tensors["w1_weight"],
            w1_weight_sf=tensors["w1_weight_sf"],
            w1_alpha=tensors["w1_alpha"],
            fc2_input_scale=tensors["fc2_input_scale"],
            w2_weight=tensors["w2_weight"],
            w2_weight_sf=tensors["w2_weight_sf"],
            w2_alpha=tensors["w2_alpha"],
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
        )

        ref_output = compute_reference_moe_fp4(
            hidden_states=tensors["x_bf16"].float().cuda(),
            gemm1_weights=tensors["w1_weight_bf16"].float().cuda(),
            gemm2_weights=tensors["w2_weight_bf16"].float().cuda(),
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_tokens=num_tokens,
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            fc2_input_scale=None,
        )

        passed, percent_within, atol = check_accuracy(result, ref_output)
        assert passed, (
            f"W4A16 direct micro wrapper: {percent_within * 100:.2f}% "
            f"within tolerance (atol={atol:.4f})"
        )

    def test_w4a16_direct_micro_cuda_graph(self):
        """CUDA graph replay test for the W4A16 route-packing wrapper path."""
        from flashinfer import B12xMoEWrapper

        num_tokens, hidden_size, intermediate_size = 2, 512, 256
        num_experts, top_k = 64, 2

        tensors = create_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=top_k,
            seed=780,
        )

        moe = B12xMoEWrapper(
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            quant_mode="w4a16",
            use_cuda_graph=True,
            max_num_tokens=num_tokens,
        )

        for _ in range(3):
            moe.run(
                x=tensors["x_bf16"],
                w1_weight=tensors["w1_weight"],
                w1_weight_sf=tensors["w1_weight_sf"],
                w1_alpha=tensors["w1_alpha"],
                fc2_input_scale=tensors["fc2_input_scale"],
                w2_weight=tensors["w2_weight"],
                w2_weight_sf=tensors["w2_weight_sf"],
                w2_alpha=tensors["w2_alpha"],
                token_selected_experts=tensors["token_selected_experts"],
                token_final_scales=tensors["token_final_scales"],
            )
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = moe.run(
                x=tensors["x_bf16"],
                w1_weight=tensors["w1_weight"],
                w1_weight_sf=tensors["w1_weight_sf"],
                w1_alpha=tensors["w1_alpha"],
                fc2_input_scale=tensors["fc2_input_scale"],
                w2_weight=tensors["w2_weight"],
                w2_weight_sf=tensors["w2_weight_sf"],
                w2_alpha=tensors["w2_alpha"],
                token_selected_experts=tensors["token_selected_experts"],
                token_final_scales=tensors["token_final_scales"],
            )
        graph.replay()
        torch.cuda.synchronize()

        assert output.shape == (num_tokens, hidden_size)
        assert torch.isfinite(output).all()
        assert not (output == 0).all()

    def test_w4a16_direct_micro_workspace_capacity(self):
        """The unified allocator reserves W4A16 route and GEMM scratch space."""
        from flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_dispatch import (
            allocate_sm120_moe_workspace,
        )

        num_tokens, hidden_size, intermediate_size = 2, 512, 256
        num_experts, top_k = 64, 2
        routed_rows = num_tokens * top_k
        workspace = allocate_sm120_moe_workspace(
            state_E=num_experts,
            weight_E=num_experts,
            routed_rows=routed_rows,
            k=hidden_size,
            n=intermediate_size,
            num_topk=top_k,
            device=torch.device("cuda"),
            quant_mode="w4a16",
        )

        assert workspace.quant_mode == "w4a16"
        assert workspace.routed_rows_capacity >= routed_rows
        assert workspace.intermediate_cache13.numel() >= routed_rows * max(
            hidden_size, 2 * intermediate_size
        )
        assert workspace.intermediate_cache2.shape == (
            workspace.routed_rows_capacity,
            intermediate_size,
        )
        assert workspace.fc1_c_tmp.numel() > 0
        assert workspace.fc2_c_tmp.numel() > 0
        assert workspace.packed_route_indices.numel() >= routed_rows
        assert workspace.block_expert_ids.numel() > 0
        assert workspace.expert_offsets.numel() == workspace.route_num_experts + 1

    def test_micro_single_token_unique_path(self):
        """Test the all_rows_unique fast path (num_tokens=1, top_k=8).

        With 1 token and 8 experts, every expert has exactly 1 row.
        The micro kernel detects this and uses O(1) work tile assignment.
        """
        from flashinfer import B12xMoEWrapper

        num_tokens, hidden_size, intermediate_size = 1, 256, 512
        num_experts, top_k = 256, 8

        tensors = create_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=top_k,
        )

        moe = B12xMoEWrapper(
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            use_cuda_graph=False,
        )

        result = moe.run(
            x=tensors["x_bf16"],
            w1_weight=tensors["w1_weight"],
            w1_weight_sf=tensors["w1_weight_sf"],
            w1_alpha=tensors["w1_alpha"],
            fc2_input_scale=tensors["fc2_input_scale"],
            w2_weight=tensors["w2_weight"],
            w2_weight_sf=tensors["w2_weight_sf"],
            w2_alpha=tensors["w2_alpha"],
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
        )

        assert result.shape == (1, hidden_size)
        assert not torch.isnan(result).any()
        assert not torch.isinf(result).any()

        ref_output = compute_reference_moe_fp4(
            hidden_states=tensors["x_bf16"].float().cuda(),
            gemm1_weights=tensors["w1_weight_bf16"].float().cuda(),
            gemm2_weights=tensors["w2_weight_bf16"].float().cuda(),
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_tokens=num_tokens,
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            fc2_input_scale=tensors["fc2_input_scale"],
        )

        passed, percent_within, atol = check_accuracy(result, ref_output)
        assert passed, (
            f"Micro unique path: {percent_within * 100:.2f}% within tolerance "
            f"(atol={atol:.4f})"
        )

    @pytest.mark.parametrize(
        "num_tokens,top_k,num_experts",
        [
            (2, 8, 8),  # total_pairs=16 > num_local_experts=8
            (4, 8, 16),  # total_pairs=32 > num_local_experts=16
            (4, 4, 8),  # total_pairs=16 > num_local_experts=8
        ],
    )
    def test_micro_pairs_exceed_local_experts(
        self, num_tokens: int, top_k: int, num_experts: int
    ):
        """Regression test: micro kernel when num_tokens * top_k > num_local_experts.

        The workspace compact_topk_ids buffer was previously sized state_E
        (num_local_experts), but the micro kernel fills it with total_pairs =
        num_tokens * top_k.  When total_pairs > num_local_experts the assertion
        'flat_ids.numel() <= workspace.compact_topk_ids.numel()' fired.

        Fixed by sizing compact_topk_ids as max(state_E, max_rows).
        """
        from flashinfer import b12x_fused_moe

        hidden_size, intermediate_size = 256, 512

        tensors = create_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=top_k,
        )

        result = b12x_fused_moe(
            x=tensors["x_bf16"],
            w1_weight=tensors["w1_weight"],
            w1_weight_sf=tensors["w1_weight_sf"],
            w1_alpha=tensors["w1_alpha"],
            fc2_input_scale=tensors["fc2_input_scale"],
            w2_weight=tensors["w2_weight"],
            w2_weight_sf=tensors["w2_weight_sf"],
            w2_alpha=tensors["w2_alpha"],
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_experts=num_experts,
            top_k=top_k,
        )

        assert result.shape == (num_tokens, hidden_size)
        assert not torch.isnan(result).any()
        assert not torch.isinf(result).any()

        ref_output = compute_reference_moe_fp4(
            hidden_states=tensors["x_bf16"].float().cuda(),
            gemm1_weights=tensors["w1_weight_bf16"].float().cuda(),
            gemm2_weights=tensors["w2_weight_bf16"].float().cuda(),
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_tokens=num_tokens,
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            fc2_input_scale=tensors["fc2_input_scale"],
        )

        passed, percent_within, atol = check_accuracy(result, ref_output)
        assert passed, (
            f"Micro pairs>experts: {percent_within * 100:.2f}% within tolerance "
            f"(atol={atol:.4f}, tokens={num_tokens}, top_k={top_k}, experts={num_experts})"
        )


# =============================================================================
# Test Class: ReLU2 Activation (SM120-only, non-gated)
# =============================================================================


@cute_dsl_available
@sm120_required
@cuda_13_required
class TestRelu2Activation:
    """Tests for ReLU2 activation (non-gated, Nemotron-Super)."""

    @pytest.mark.parametrize(
        "hidden_size,intermediate_size", [(256, 512), (1024, 2048)]
    )
    @pytest.mark.parametrize("top_k", [1, 2, 8])
    @pytest.mark.parametrize("num_tokens", [1, 2, 128, 512])
    @pytest.mark.parametrize("num_experts", [256])
    def test_relu2_functional_accuracy(
        self,
        num_tokens: int,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int,
    ):
        """Accuracy test for ReLU2 via b12x functional API."""
        from flashinfer import b12x_fused_moe

        tensors = create_relu2_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=top_k,
        )

        result = b12x_fused_moe(
            x=tensors["x_bf16"],
            w1_weight=tensors["w1_weight"],
            w1_weight_sf=tensors["w1_weight_sf"],
            w1_alpha=tensors["w1_alpha"],
            fc2_input_scale=tensors["fc2_input_scale"],
            w2_weight=tensors["w2_weight"],
            w2_weight_sf=tensors["w2_weight_sf"],
            w2_alpha=tensors["w2_alpha"],
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_experts=num_experts,
            top_k=top_k,
            activation="relu2",
        )

        assert result.shape == (num_tokens, hidden_size)
        assert not torch.isnan(result).any()
        assert not torch.isinf(result).any()

        ref_output = compute_reference_moe_relu2(
            hidden_states=tensors["x_bf16"].float().cuda(),
            fc1_weights=tensors["w1_weight_bf16"].float().cuda(),
            fc2_weights=tensors["w2_weight_bf16"].float().cuda(),
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_tokens=num_tokens,
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            fc2_input_scale=tensors["fc2_input_scale"],
        )

        passed, percent_within, atol = check_accuracy(result, ref_output)
        assert passed, (
            f"ReLU2: {percent_within * 100:.2f}% within tolerance "
            f"(atol={atol:.4f}, tokens={num_tokens})"
        )

    @pytest.mark.parametrize("num_tokens", [64, 384])
    def test_relu2_w4a16_functional_accuracy(self, num_tokens: int):
        """Accuracy test for ReLU2 with the W4A16 activation path."""
        from flashinfer import b12x_fused_moe

        hidden_size, intermediate_size = 256, 512
        num_experts, top_k = 256, 2
        tensors = create_relu2_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=top_k,
            seed=123,
        )

        result = b12x_fused_moe(
            x=tensors["x_bf16"],
            w1_weight=tensors["w1_weight"],
            w1_weight_sf=tensors["w1_weight_sf"],
            w1_alpha=tensors["w1_alpha"],
            w2_weight=tensors["w2_weight"],
            w2_weight_sf=tensors["w2_weight_sf"],
            w2_alpha=tensors["w2_alpha"],
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_experts=num_experts,
            top_k=top_k,
            activation="relu2",
            quant_mode="w4a16",
        )

        ref_output = compute_reference_moe_relu2(
            hidden_states=tensors["x_bf16"].float().cuda(),
            fc1_weights=tensors["w1_weight_bf16"].float().cuda(),
            fc2_weights=tensors["w2_weight_bf16"].float().cuda(),
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_tokens=num_tokens,
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            fc2_input_scale=None,
        )

        passed, percent_within, atol = check_accuracy(result, ref_output)
        assert passed, (
            f"ReLU2 W4A16: {percent_within * 100:.2f}% within tolerance "
            f"(atol={atol:.4f}, tokens={num_tokens})"
        )

    def test_relu2_wrapper_accuracy(self):
        """Accuracy test for ReLU2 via B12xMoEWrapper."""
        from flashinfer import B12xMoEWrapper

        num_tokens, hidden_size, intermediate_size = 128, 256, 512
        num_experts, top_k = 256, 2

        tensors = create_relu2_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=top_k,
        )

        moe = B12xMoEWrapper(
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            use_cuda_graph=False,
            activation="relu2",
        )

        result = moe.run(
            x=tensors["x_bf16"],
            w1_weight=tensors["w1_weight"],
            w1_weight_sf=tensors["w1_weight_sf"],
            w1_alpha=tensors["w1_alpha"],
            fc2_input_scale=tensors["fc2_input_scale"],
            w2_weight=tensors["w2_weight"],
            w2_weight_sf=tensors["w2_weight_sf"],
            w2_alpha=tensors["w2_alpha"],
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
        )

        assert result.shape == (num_tokens, hidden_size)
        assert not torch.isnan(result).any()

        ref_output = compute_reference_moe_relu2(
            hidden_states=tensors["x_bf16"].float().cuda(),
            fc1_weights=tensors["w1_weight_bf16"].float().cuda(),
            fc2_weights=tensors["w2_weight_bf16"].float().cuda(),
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_tokens=num_tokens,
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            fc2_input_scale=tensors["fc2_input_scale"],
        )

        passed, percent_within, atol = check_accuracy(result, ref_output)
        assert passed, (
            f"ReLU2 wrapper: {percent_within * 100:.2f}% within tolerance "
            f"(atol={atol:.4f})"
        )

    def test_relu2_micro_accuracy(self):
        """Accuracy test for ReLU2 with micro kernel (small decode batch)."""
        from flashinfer import b12x_fused_moe

        num_tokens, hidden_size, intermediate_size = 2, 256, 512
        num_experts, top_k = 256, 2

        tensors = create_relu2_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=top_k,
        )

        result = b12x_fused_moe(
            x=tensors["x_bf16"],
            w1_weight=tensors["w1_weight"],
            w1_weight_sf=tensors["w1_weight_sf"],
            w1_alpha=tensors["w1_alpha"],
            fc2_input_scale=tensors["fc2_input_scale"],
            w2_weight=tensors["w2_weight"],
            w2_weight_sf=tensors["w2_weight_sf"],
            w2_alpha=tensors["w2_alpha"],
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_experts=num_experts,
            top_k=top_k,
            activation="relu2",
        )

        assert result.shape == (num_tokens, hidden_size)
        assert not torch.isnan(result).any()

        ref_output = compute_reference_moe_relu2(
            hidden_states=tensors["x_bf16"].float().cuda(),
            fc1_weights=tensors["w1_weight_bf16"].float().cuda(),
            fc2_weights=tensors["w2_weight_bf16"].float().cuda(),
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_tokens=num_tokens,
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            fc2_input_scale=tensors["fc2_input_scale"],
        )

        passed, percent_within, atol = check_accuracy(result, ref_output)
        assert passed, (
            f"ReLU2 micro: {percent_within * 100:.2f}% within tolerance "
            f"(atol={atol:.4f})"
        )

    @pytest.mark.parametrize("num_tokens", [1, 4])
    def test_relu2_direct_micro_forced_accuracy(self, monkeypatch, num_tokens: int):
        """Forced direct micro backend with the non-gated ReLU2 activation."""
        from flashinfer import b12x_fused_moe
        from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_dispatch

        monkeypatch.setattr(moe_dispatch, "_FORCED_BACKEND", "direct_micro")

        hidden_size, intermediate_size = 256, 512
        num_experts, top_k = 256, 2

        tensors = create_relu2_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=top_k,
        )

        result = b12x_fused_moe(
            x=tensors["x_bf16"],
            w1_weight=tensors["w1_weight"],
            w1_weight_sf=tensors["w1_weight_sf"],
            w1_alpha=tensors["w1_alpha"],
            fc2_input_scale=tensors["fc2_input_scale"],
            w2_weight=tensors["w2_weight"],
            w2_weight_sf=tensors["w2_weight_sf"],
            w2_alpha=tensors["w2_alpha"],
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_experts=num_experts,
            top_k=top_k,
            activation="relu2",
        )

        assert result.shape == (num_tokens, hidden_size)
        assert not torch.isnan(result).any()

        ref_output = compute_reference_moe_relu2(
            hidden_states=tensors["x_bf16"].float().cuda(),
            fc1_weights=tensors["w1_weight_bf16"].float().cuda(),
            fc2_weights=tensors["w2_weight_bf16"].float().cuda(),
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_tokens=num_tokens,
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            fc2_input_scale=tensors["fc2_input_scale"],
        )

        passed, percent_within, atol = check_accuracy(result, ref_output)
        assert passed, (
            f"ReLU2 direct micro: {percent_within * 100:.2f}% within tolerance "
            f"(atol={atol:.4f}, tokens={num_tokens})"
        )

    def test_relu2_direct_micro_ignores_swiglu_limit(self, monkeypatch):
        """A caller-supplied swiglu_limit must be accepted and ignored for
        relu2 on the direct micro path, like on the MMA kernels."""
        from flashinfer import b12x_fused_moe
        from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_dispatch

        monkeypatch.setattr(moe_dispatch, "_FORCED_BACKEND", "direct_micro")

        num_tokens, hidden_size, intermediate_size = 2, 256, 512
        num_experts, top_k = 256, 2

        tensors = create_relu2_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=top_k,
        )

        result = b12x_fused_moe(
            x=tensors["x_bf16"],
            w1_weight=tensors["w1_weight"],
            w1_weight_sf=tensors["w1_weight_sf"],
            w1_alpha=tensors["w1_alpha"],
            fc2_input_scale=tensors["fc2_input_scale"],
            w2_weight=tensors["w2_weight"],
            w2_weight_sf=tensors["w2_weight_sf"],
            w2_alpha=tensors["w2_alpha"],
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_experts=num_experts,
            top_k=top_k,
            activation="relu2",
            swiglu_limit=7.0,
        )

        assert result.shape == (num_tokens, hidden_size)
        assert not torch.isnan(result).any()

        ref_output = compute_reference_moe_relu2(
            hidden_states=tensors["x_bf16"].float().cuda(),
            fc1_weights=tensors["w1_weight_bf16"].float().cuda(),
            fc2_weights=tensors["w2_weight_bf16"].float().cuda(),
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_tokens=num_tokens,
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            fc2_input_scale=tensors["fc2_input_scale"],
        )

        passed, percent_within, atol = check_accuracy(result, ref_output)
        assert passed, (
            f"ReLU2 with ignored swiglu_limit: {percent_within * 100:.2f}% "
            f"within tolerance (atol={atol:.4f})"
        )

    def test_relu2_w4a16_direct_micro_accuracy(self):
        """Accuracy test for ReLU2 with the W4A16 route-packing small-batch path."""
        from flashinfer import b12x_fused_moe

        num_tokens, hidden_size, intermediate_size = 2, 512, 256
        num_experts, top_k = 64, 2

        tensors = create_relu2_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=top_k,
            seed=779,
        )

        result = b12x_fused_moe(
            x=tensors["x_bf16"],
            w1_weight=tensors["w1_weight"],
            w1_weight_sf=tensors["w1_weight_sf"],
            w1_alpha=tensors["w1_alpha"],
            fc2_input_scale=tensors["fc2_input_scale"],
            w2_weight=tensors["w2_weight"],
            w2_weight_sf=tensors["w2_weight_sf"],
            w2_alpha=tensors["w2_alpha"],
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_experts=num_experts,
            top_k=top_k,
            activation="relu2",
            quant_mode="w4a16",
        )

        ref_output = compute_reference_moe_relu2(
            hidden_states=tensors["x_bf16"].float().cuda(),
            fc1_weights=tensors["w1_weight_bf16"].float().cuda(),
            fc2_weights=tensors["w2_weight_bf16"].float().cuda(),
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_tokens=num_tokens,
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            fc2_input_scale=None,
        )

        passed, percent_within, atol = check_accuracy(result, ref_output)
        assert passed, (
            f"ReLU2 W4A16 direct micro: {percent_within * 100:.2f}% "
            f"within tolerance (atol={atol:.4f})"
        )

    def test_relu2_cuda_graph(self):
        """Test ReLU2 with CUDA graph capture and replay."""
        from flashinfer import B12xMoEWrapper

        num_tokens, hidden_size, intermediate_size = 128, 256, 512
        num_experts, top_k = 256, 2

        tensors = create_relu2_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=num_experts,
            num_local_experts=num_experts,
            top_k=top_k,
        )

        moe = B12xMoEWrapper(
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            use_cuda_graph=True,
            max_num_tokens=num_tokens,
            activation="relu2",
        )

        # Warmup
        for _ in range(3):
            moe.run(
                x=tensors["x_bf16"],
                w1_weight=tensors["w1_weight"],
                w1_weight_sf=tensors["w1_weight_sf"],
                w1_alpha=tensors["w1_alpha"],
                fc2_input_scale=tensors["fc2_input_scale"],
                w2_weight=tensors["w2_weight"],
                w2_weight_sf=tensors["w2_weight_sf"],
                w2_alpha=tensors["w2_alpha"],
                token_selected_experts=tensors["token_selected_experts"],
                token_final_scales=tensors["token_final_scales"],
            )
        torch.cuda.synchronize()

        # Capture
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            output = moe.run(
                x=tensors["x_bf16"],
                w1_weight=tensors["w1_weight"],
                w1_weight_sf=tensors["w1_weight_sf"],
                w1_alpha=tensors["w1_alpha"],
                fc2_input_scale=tensors["fc2_input_scale"],
                w2_weight=tensors["w2_weight"],
                w2_weight_sf=tensors["w2_weight_sf"],
                w2_alpha=tensors["w2_alpha"],
                token_selected_experts=tensors["token_selected_experts"],
                token_final_scales=tensors["token_final_scales"],
            )
        torch.cuda.synchronize()

        assert output.shape == (num_tokens, hidden_size)

        # Replay and verify
        g.replay()
        torch.cuda.synchronize()
        assert not torch.isnan(output).any(), "NaN after ReLU2 CUDA graph replay"
        assert not (output == 0).all(), "All zeros after ReLU2 CUDA graph replay"


def _make_cpu_wrapper(monkeypatch, use_cuda_graph=True, **shared):
    """Build a B12xMoEWrapper without a GPU: fake CUDA 13, CPU buffers."""
    from flashinfer.fused_moe.cute_dsl import b12x_moe as b12x_moe_mod
    from flashinfer.jit import cpp_ext

    monkeypatch.setattr(cpp_ext, "get_cuda_version", _fake_cuda_13_version)
    return b12x_moe_mod.B12xMoEWrapper(
        num_experts=8,
        top_k=1,
        hidden_size=256,
        intermediate_size=128,
        use_cuda_graph=use_cuda_graph,
        max_num_tokens=2048,  # crosses the NVFP4 static/dynamic cutover (1024)
        device="cpu",
        **shared,
    )


def test_wrapper_defaults_allocate_own_buffers(monkeypatch):
    """Without sharing, each wrapper allocates its own workspaces and output."""
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_dispatch

    allocs = []
    monkeypatch.setattr(
        moe_dispatch,
        "allocate_sm120_moe_workspace",
        lambda **kw: allocs.append(kw) or object(),
    )

    first = _make_cpu_wrapper(monkeypatch)
    second = _make_cpu_wrapper(monkeypatch)

    assert len(allocs) == 4  # static + dynamic per wrapper
    assert second._static_workspace is not first._static_workspace
    assert second._dynamic_workspace is not first._dynamic_workspace
    assert second._moe_output is not first._moe_output


def test_wrapper_shared_buffers_are_reused(monkeypatch):
    """Injected shared buffers are reused instead of fresh allocations."""
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_dispatch

    allocs = []
    monkeypatch.setattr(
        moe_dispatch,
        "allocate_sm120_moe_workspace",
        lambda **kw: allocs.append(kw) or object(),
    )

    first = _make_cpu_wrapper(monkeypatch)
    assert len(allocs) == 2  # static + dynamic

    # Spy on the output factory: sharing must skip the output allocation too.
    real_empty = torch.empty
    output_allocs = []
    monkeypatch.setattr(
        torch,
        "empty",
        lambda *a, **kw: output_allocs.append((a, kw)) or real_empty(*a, **kw),
    )

    second = _make_cpu_wrapper(
        monkeypatch,
        shared_static_workspace=first._static_workspace,
        shared_dynamic_workspace=first._dynamic_workspace,
        shared_output=first._moe_output,
    )

    assert len(allocs) == 2  # nothing new allocated
    assert not output_allocs
    assert second._static_workspace is first._static_workspace
    assert second._dynamic_workspace is first._dynamic_workspace
    assert second._moe_output is first._moe_output


def test_wrapper_shared_output_is_validated(monkeypatch):
    """Incompatible shared_output buffers are rejected at construction."""
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_dispatch

    monkeypatch.setattr(
        moe_dispatch, "allocate_sm120_moe_workspace", lambda **kw: object()
    )
    bad = torch.zeros((4, 64), dtype=torch.float32)  # too small, wrong dtype
    with pytest.raises(ValueError, match="shared_output"):
        _make_cpu_wrapper(monkeypatch, shared_output=bad)


def test_wrapper_shared_buffers_require_cuda_graph(monkeypatch):
    """Shared buffers are rejected when CUDA graph mode is disabled."""
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_dispatch

    monkeypatch.setattr(
        moe_dispatch, "allocate_sm120_moe_workspace", lambda **kw: object()
    )
    output = torch.zeros((2048, 256), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="use_cuda_graph"):
        _make_cpu_wrapper(monkeypatch, use_cuda_graph=False, shared_output=output)


@pytest.mark.gpu_resources(count=2)
@sm120_required
@cuda_13_required
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two GPUs")
def test_wrapper_shared_output_rejects_other_gpu():
    """A shared_output on a different CUDA device is rejected.

    Regression test: the device check must compare the full device, including
    the index — with index-less ``device="cuda"`` resolved to the current
    device — instead of only the device type.
    """
    from flashinfer.fused_moe.cute_dsl import b12x_moe as b12x_moe_mod

    other_gpu = torch.zeros((16, 256), dtype=torch.bfloat16, device="cuda:1")
    with torch.cuda.device(0), pytest.raises(ValueError, match="shared_output"):
        b12x_moe_mod.B12xMoEWrapper(
            num_experts=8,
            top_k=1,
            hidden_size=256,
            intermediate_size=128,
            use_cuda_graph=True,
            max_num_tokens=16,
            device="cuda",  # index-less: resolves to cuda:0
            shared_output=other_gpu,
        )


# ---------------------------------------------------------------------------
# Dense-kernel borrow contract (CPU-only, pure source scan).
#
# SM12x MoE kernel classes invoke DenseGemmKernel helpers unbound, e.g.
# ``self._dense_cls._partition_fragment_SFA(self, ...)`` with ``self`` being
# the MoE kernel. Every ``self.<attr>`` read inside such a borrowed method
# (including transitive intra-class calls) must be provided by the borrower.
# Everything below works on parsed sources only — it imports no kernel
# module, so it runs even where the CuTe DSL stack is unavailable. Borrowers
# are discovered by scanning the fused_moe sources for the borrow pattern,
# so new kernels are covered without editing this test.
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).resolve().parents[2]
_FUSED_MOE_DIR = _REPO_ROOT / "flashinfer" / "fused_moe"
_DENSE_KERNEL_FILE = (
    _REPO_ROOT
    / "flashinfer"
    / "gemm"
    / "kernels"
    / "dense_blockscaled_gemm_sm120_b12x.py"
)


def _class_def(path, name):
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    raise AssertionError(f"{name} not found in {path}")


def _self_deps(class_def, entry):
    """All ``self.<attr>`` reads reachable from method ``entry``."""
    methods = {n.name: n for n in class_def.body if isinstance(n, ast.FunctionDef)}
    deps, seen, stack = set(), set(), [entry]
    while stack:
        name = stack.pop()
        if name in seen or name not in methods:
            continue
        seen.add(name)
        for node in ast.walk(methods[name]):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == "self"
            ):
                deps.add(node.attr)
                stack.append(node.attr)
    deps.discard(entry)  # the borrowed method itself stays on DenseGemmKernel
    return deps


def _provided(class_def):
    """Attributes a class offers: its methods and ``self.<attr>`` assignments."""
    out = set()
    for node in ast.walk(class_def):
        if isinstance(node, ast.FunctionDef):
            out.add(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            out.update(
                t.attr
                for t in targets
                if isinstance(t, ast.Attribute)
                and isinstance(t.value, ast.Name)
                and t.value.id == "self"
            )
    return out


def _borrowed_method_name(node):
    """Match ``self._dense_cls.<name>(self, ...)``; return the method name."""
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Attribute)
        and node.func.value.attr == "_dense_cls"
        and node.args
        and isinstance(node.args[0], ast.Name)
        and node.args[0].id == "self"
    ):
        return node.func.attr
    return None


def _dense_cls_target(class_def):
    """Class referred to by ``_dense_cls``, in any common assignment form."""
    for node in ast.walk(class_def):
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        if not any(
            (isinstance(t, ast.Attribute) and t.attr == "_dense_cls")
            or (isinstance(t, ast.Name) and t.id == "_dense_cls")
            for t in targets
        ):
            continue
        if isinstance(node.value, ast.Name):
            return node.value.id
        if isinstance(node.value, ast.Attribute):
            return node.value.attr  # e.g. kernels.DenseGemmKernel
    return None


def _find_borrowers():
    """All (file, class, borrowed methods, _dense_cls target) in fused_moe."""
    out = []
    for path in sorted(_FUSED_MOE_DIR.rglob("*.py")):
        source = path.read_text()
        # Every borrow site names `_dense_cls`; skipping files without it avoids
        # parsing the whole fused_moe tree (~0.5M lines) at collection time.
        if "_dense_cls" not in source:
            continue
        classes = (
            n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.ClassDef)
        )
        for cls in classes:
            borrowed = {
                name for node in ast.walk(cls) if (name := _borrowed_method_name(node))
            }
            if borrowed:
                out.append((path.name, cls, borrowed, _dense_cls_target(cls)))
    return out


_DENSE_KERNEL_CLASS = _class_def(_DENSE_KERNEL_FILE, "DenseGemmKernel")
_BORROW_CONTRACT_CASES = _find_borrowers()


def test_borrower_discovery_is_non_empty():
    # An empty discovery would silently skip the parametrized contract test.
    assert _BORROW_CONTRACT_CASES, (
        "no `_dense_cls` borrow sites found; if a refactor renamed `_dense_cls` "
        "or changed the borrow idiom, update discovery here — if the pattern was "
        "intentionally removed, delete this test section."
    )


@pytest.mark.parametrize(
    "path_name,cls,borrowed,target",
    _BORROW_CONTRACT_CASES,
    ids=[f"{p}:{c.name}" for p, c, _, _ in _BORROW_CONTRACT_CASES],
)
def test_borrowed_dense_method_self_deps(path_name, cls, borrowed, target):
    assert target == "DenseGemmKernel", (
        f"{cls.name} borrows via _dense_cls={target!r}; if it references a "
        f"different kernel class, extend this test to resolve it."
    )
    provided = _provided(cls)
    for name in borrowed:
        missing = _self_deps(_DENSE_KERNEL_CLASS, name) - provided
        assert not missing, (
            f"{cls.name} borrows DenseGemmKernel.{name}() but does not provide "
            f"{sorted(missing)}; make the helper a module-level function or add "
            f"it to {cls.name}."
        )


@cute_dsl_available
@sm120_required
@cuda_13_required
class TestB12xMoEStatefulAccuracy:
    """Numerical regressions for weight preparation and reusable workspaces."""

    @staticmethod
    def _inputs(
        num_tokens,
        intermediate=320,
        experts=64,
        hidden=256,
        top_k=2,
        *,
        vary_block_scales=True,
        seed=42,
    ):
        tensors = create_moe_tensors(
            num_tokens,
            hidden,
            intermediate,
            experts,
            experts,
            top_k,
            vary_block_scales=vary_block_scales,
            seed=seed,
        )
        kwargs = {
            name: tensors[name]
            for name in (
                "w1_weight",
                "w1_weight_sf",
                "w1_alpha",
                "w2_weight",
                "w2_weight_sf",
                "w2_alpha",
                "fc2_input_scale",
                "token_selected_experts",
                "token_final_scales",
            )
        }
        kwargs["x"] = tensors["x_bf16"]
        return tensors, kwargs

    @staticmethod
    def _wrapper(kwargs, max_num_tokens=8192):
        from flashinfer import B12xMoEWrapper

        return B12xMoEWrapper(
            num_experts=kwargs["w1_weight"].shape[0],
            top_k=kwargs["token_selected_experts"].shape[1],
            hidden_size=kwargs["x"].shape[1],
            intermediate_size=kwargs["w2_weight"].shape[2] * 2,
            use_cuda_graph=True,
            max_num_tokens=max_num_tokens,
        )

    @staticmethod
    def _reference(tensors, kwargs):
        experts = kwargs["w1_weight"].shape[0]
        return compute_reference_moe_fp4(
            hidden_states=kwargs["x"].float(),
            gemm1_weights=tensors["w1_weight_bf16"].float(),
            gemm2_weights=tensors["w2_weight_bf16"].float(),
            token_selected_experts=kwargs["token_selected_experts"],
            token_final_scales=kwargs["token_final_scales"],
            num_tokens=kwargs["x"].shape[0],
            num_experts=experts,
            top_k=kwargs["token_selected_experts"].shape[1],
            hidden_size=kwargs["x"].shape[1],
            intermediate_size=kwargs["w2_weight"].shape[2] * 2,
            fc2_input_scale=tensors["fc2_input_scale"],
        )

    @staticmethod
    def _assert_accuracy(actual, expected):
        assert torch.isfinite(actual).all()
        passed, percent, atol = check_accuracy(actual, expected)
        assert passed, f"{percent * 100:.2f}% within tolerance (atol={atol:.4f})"
        relative_error = (actual.float() - expected.float()).norm() / (
            expected.float().norm().clamp_min(1e-12)
        )
        assert relative_error.item() < 0.30

    @pytest.mark.parametrize("intermediate", [192, 320, 448, 576, 640, 704])
    def test_source_scales_eager_and_graph_accuracy(self, intermediate, monkeypatch):
        from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_dispatch as md

        monkeypatch.setattr(md, "_FORCED_BACKEND", "static")
        tensors, kwargs = self._inputs(200, intermediate)
        wrapper = self._wrapper(kwargs)
        expected = self._reference(tensors, kwargs)
        eager = wrapper.run(**kwargs).clone()
        self._assert_accuracy(eager, expected)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = wrapper.run(**kwargs)
        for _ in range(3):
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(captured, eager, rtol=0, atol=0)
        monkeypatch.setattr(md, "static_source_scales", lambda *args: False)
        padded = self._wrapper(kwargs).run(**kwargs)
        torch.testing.assert_close(padded, eager, rtol=0, atol=0)

    @pytest.mark.parametrize("api", ["functional", "wrapper"])
    @pytest.mark.parametrize(
        "num_tokens,hidden,intermediate",
        [
            (1024, 256, 320),  # Lazy source-scale padding for dynamic.
            (1024, 256, 512),  # Aligned control; no lazy padding.
            (1, 2560, 160),  # Direct-micro fallback needs padded FP4 weights.
            (200, 256, 144),  # True extent cannot meet the TMA stride alignment.
        ],
    )
    def test_warmed_api_cuda_graph_accuracy(
        self, api, num_tokens, hidden, intermediate, monkeypatch
    ):
        from flashinfer import b12x_fused_moe
        from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_dispatch as md

        monkeypatch.setattr(md, "_FORCED_BACKEND", None)
        _clear_static_cutover_env(monkeypatch)
        tensors, kwargs = self._inputs(
            num_tokens, intermediate, experts=8, hidden=hidden
        )
        expected = self._reference(tensors, kwargs)
        if api == "functional":
            output = torch.empty_like(kwargs["x"])
            launch = lambda: b12x_fused_moe(
                **kwargs, num_experts=8, top_k=2, output=output
            )
        else:
            wrapper = self._wrapper(kwargs, max_num_tokens=num_tokens)
            launch = lambda: wrapper.run(**kwargs)
        # Each functional call recreates its weight views; warm-up must still
        # make cached preparation available to the capture call.
        for _ in range(3):
            eager = launch().clone()
        self._assert_accuracy(eager, expected)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = launch()
        for _ in range(3):
            graph.replay()
            torch.cuda.synchronize()
            self._assert_accuracy(captured, expected)
            torch.testing.assert_close(captured, eager, rtol=2e-2, atol=2e-2)

    @pytest.mark.parametrize("num_tokens", [32, 33, 65])
    @pytest.mark.parametrize("merged", [False, True])
    def test_hot_expert_tile_boundary_accuracy(self, num_tokens, merged, monkeypatch):
        from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_dispatch as md

        monkeypatch.setattr(md, "_FORCED_BACKEND", "static")
        monkeypatch.setattr(md, "_static_merged_groups", lambda n, routed_pairs: merged)
        tensors, kwargs = self._inputs(num_tokens, experts=4)
        kwargs["token_selected_experts"][:] = torch.tensor([0, 1], device="cuda")
        kwargs["token_final_scales"].fill_(0.5)
        wrapper = self._wrapper(kwargs)
        expected = self._reference(tensors, kwargs)
        eager = wrapper.run(**kwargs).clone()
        self._assert_accuracy(eager, expected)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = wrapper.run(**kwargs)
        for _ in range(3):
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(captured, eager, rtol=0, atol=0)

    @pytest.mark.parametrize("deferred", [False, True])
    def test_reused_workspace_eager_and_graph_accuracy(self, deferred, monkeypatch):
        from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_dispatch as md

        monkeypatch.setattr(
            md, "_static_deferred_init", lambda routed_pairs=None: deferred
        )
        tensors, inputs = self._inputs(1024)
        wrapper = self._wrapper(inputs)
        cases = []
        for backend, num_tokens in (
            ("static", 200),
            ("micro", 4),
            ("dynamic", 1024),
            ("static", 33),
        ):
            kwargs = dict(inputs)
            for name in ("x", "token_selected_experts", "token_final_scales"):
                kwargs[name] = inputs[name][:num_tokens]
            monkeypatch.setattr(md, "_FORCED_BACKEND", backend)
            expected = self._reference(tensors, kwargs)
            eager = wrapper.run(**kwargs).clone()
            self._assert_accuracy(eager, expected)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = wrapper.run(**kwargs)
            cases.append((backend, kwargs, expected, eager, graph, captured))
        for _ in range(3):
            for backend, kwargs, expected, eager, graph, captured in cases:
                monkeypatch.setattr(md, "_FORCED_BACKEND", backend)
                self._assert_accuracy(wrapper.run(**kwargs), expected)
                graph.replay()
                torch.cuda.synchronize()
                self._assert_accuracy(captured, expected)
                if backend == "static":
                    torch.testing.assert_close(captured, eager, rtol=0, atol=0)
                else:
                    torch.testing.assert_close(captured, eager, rtol=2e-2, atol=2e-2)

    @pytest.mark.parametrize("backend,num_tokens", [("micro", 4), ("dynamic", 576)])
    @pytest.mark.parametrize("weight", ["w1_weight", "w2_weight"])
    @pytest.mark.parametrize(
        "api,intermediate", [("wrapper", 320), ("functional", 160)]
    )
    def test_strided_weights_eager_and_graph_accuracy(
        self, backend, num_tokens, weight, api, intermediate, monkeypatch
    ):
        from flashinfer import b12x_fused_moe
        from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_dispatch as md

        monkeypatch.setattr(md, "_FORCED_BACKEND", backend)
        tensors, kwargs = self._inputs(num_tokens, intermediate=intermediate)
        expected = self._reference(tensors, kwargs)
        packed = kwargs[weight]
        kwargs[weight] = torch.stack((packed, torch.zeros_like(packed)), -1)[..., 0]
        if api == "wrapper":
            wrapper = self._wrapper(kwargs, max_num_tokens=num_tokens)
            launch = lambda: wrapper.run(**kwargs)
        else:
            output = torch.empty_like(kwargs["x"])
            launch = lambda: b12x_fused_moe(
                **kwargs, num_experts=64, top_k=2, output=output
            )
        eager = launch().clone()
        self._assert_accuracy(eager, expected)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = launch()
        for _ in range(3):
            graph.replay()
            torch.cuda.synchronize()
            self._assert_accuracy(captured, expected)
            torch.testing.assert_close(captured, eager, rtol=2e-2, atol=2e-2)

    @pytest.mark.parametrize("backend", ["static", "dynamic"])
    @pytest.mark.parametrize("inference_scale", [False, True])
    def test_live_fc2_scale_eager_and_graph_accuracy(
        self, backend, inference_scale, monkeypatch
    ):
        from flashinfer import b12x_fused_moe
        from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_dispatch as md

        # E == I used to make the weight-padding helper also pad the live scale.
        tensors, kwargs = self._inputs(17, experts=320)
        with torch.inference_mode(inference_scale):
            kwargs["fc2_input_scale"] = torch.ones(320, device="cuda")
        monkeypatch.setattr(md, "_FORCED_BACKEND", backend)
        wrapper = self._wrapper(kwargs)
        before = wrapper.run(**kwargs).clone()
        self._assert_accuracy(before, self._reference(tensors, kwargs))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = wrapper.run(**kwargs)
        with torch.inference_mode():
            kwargs["fc2_input_scale"].copy_(
                torch.linspace(0.25, 1.75, 320, device="cuda")
            )
        fresh_kwargs = dict(kwargs, fc2_input_scale=kwargs["fc2_input_scale"].clone())
        expected = self._wrapper(fresh_kwargs).run(**fresh_kwargs).clone()
        eager = wrapper.run(**kwargs).clone()
        graph.replay()
        replayed = captured.clone()
        functional = b12x_fused_moe(**kwargs, num_experts=320, top_k=2).clone()
        assert not torch.equal(before, expected)
        for actual in (eager, replayed, functional):
            assert torch.isfinite(actual).all()
            error = (actual.float() - expected.float()).norm() / expected.float().norm()
            assert error.item() < 0.01

    @pytest.mark.parametrize("num_tokens", [200, 1024])
    @pytest.mark.parametrize("scale_name", ["w1_alpha", "input_global_scale"])
    @pytest.mark.parametrize("per_expert", [False, True])
    def test_live_fc1_scale_eager_and_graph_accuracy(
        self, num_tokens, scale_name, per_expert
    ):
        _, kwargs = self._inputs(num_tokens, experts=8)
        kwargs["input_global_scale"] = torch.full(
            (8,) if per_expert else (1,), 0.75, device="cuda"
        )
        with torch.inference_mode():
            kwargs[scale_name] = kwargs[scale_name].clone()
        wrapper = self._wrapper(kwargs)
        with torch.inference_mode():
            wrapper.run(**kwargs)
            kwargs[scale_name].mul_(1.25)
        eager = wrapper.run(**kwargs).clone()
        expected = self._wrapper(kwargs).run(**kwargs).clone()
        torch.testing.assert_close(eager, expected, rtol=1e-2, atol=1e-3)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = wrapper.run(**kwargs)
        for factor in (0.5, 1.5):
            with torch.inference_mode():
                kwargs[scale_name].mul_(factor)
            graph.replay()
            torch.cuda.synchronize()
            fresh_kwargs = dict(kwargs, **{scale_name: kwargs[scale_name].clone()})
            expected = self._wrapper(fresh_kwargs).run(**fresh_kwargs).clone()
            assert torch.isfinite(captured).all()
            torch.testing.assert_close(captured, expected, rtol=1e-2, atol=1e-3)

    @pytest.mark.parametrize(
        "shape", [(256, 4096, 128, 8), (8, 2560, 64, 2), (256, 4096, 64, 8)]
    )
    @pytest.mark.parametrize("num_tokens", [1, 2, 4])
    def test_single_slice_decode_accuracy(self, shape, num_tokens):
        experts, hidden, intermediate, top_k = shape
        tensors, kwargs = self._inputs(
            num_tokens,
            intermediate,
            experts,
            hidden,
            top_k,
            vary_block_scales=False,
            seed=21,
        )
        actual = self._wrapper(kwargs).run(**kwargs)
        self._assert_accuracy(actual, self._reference(tensors, kwargs))


(
    _DIRECT_SCALE_EXPERTS,
    _DIRECT_SCALE_HIDDEN,
    _DIRECT_SCALE_INTERMEDIATE,
    _DIRECT_SCALE_TOPK,
) = 512, 2560, 320, 10


def _direct_scale_decode_weight(packed, scales):
    # The checkpoint bytes store the low nibble first. These are logical
    # weights before either activation quantizer, with no kernel arithmetic.
    lut = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6],
        device=packed.device,
        dtype=torch.float32,
    )
    codes = torch.stack((packed & 15, packed >> 4), -1).long()
    values = lut[codes].reshape(packed.shape[0], packed.shape[1] * 2)
    return values * scales.repeat_interleave(16, dim=1)


@pytest.fixture(scope="module")
def direct_scale_inputs(request):
    from flashinfer.cute_dsl.utils import convert_sf_from_mma_layout
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_w4a16_host import (
        unswizzle_block_scale,
    )
    from .utils import create_moe_tensors

    if torch.cuda.get_device_capability()[0] != 12:
        pytest.skip("SM120/SM121 required")
    previous_tf32 = torch.backends.cuda.matmul.allow_tf32
    request.addfinalizer(
        lambda: setattr(torch.backends.cuda.matmul, "allow_tf32", previous_tf32)
    )
    torch.backends.cuda.matmul.allow_tf32 = False
    t = create_moe_tensors(
        num_tokens=6,
        hidden_size=_DIRECT_SCALE_HIDDEN,
        intermediate_size=_DIRECT_SCALE_INTERMEDIATE,
        num_experts=_DIRECT_SCALE_EXPERTS,
        num_local_experts=_DIRECT_SCALE_EXPERTS,
        top_k=_DIRECT_SCALE_TOPK,
        seed=20260916,
        interleave_gated_weights=False,
        use_nontrivial_alphas=True,
    )
    decoded = {}
    for key, rows, cols in (
        ("w1", 2 * _DIRECT_SCALE_INTERMEDIATE, _DIRECT_SCALE_HIDDEN),
        ("w2", _DIRECT_SCALE_HIDDEN, _DIRECT_SCALE_INTERMEDIATE),
    ):
        sf = t[key + "_weight_sf"]
        assert torch.unique(sf.view(torch.uint8).flatten()[:4096]).numel() > 1
        sw = convert_sf_from_mma_layout(sf, rows, cols, _DIRECT_SCALE_EXPERTS, 16)
        sw = sw.reshape(_DIRECT_SCALE_EXPERTS, ((rows + 127) // 128) * 128, -1)
        decoded[key] = {
            e: _direct_scale_decode_weight(
                t[key + "_weight"][e],
                unswizzle_block_scale(sw[e], rows, cols // 16),
            )
            for e in (*range(9), _DIRECT_SCALE_EXPERTS - 1)
        }
    return t, decoded


def _direct_scale_wrapper():
    from flashinfer import B12xMoEWrapper

    return B12xMoEWrapper(
        num_experts=_DIRECT_SCALE_EXPERTS,
        top_k=_DIRECT_SCALE_TOPK,
        hidden_size=_DIRECT_SCALE_HIDDEN,
        intermediate_size=_DIRECT_SCALE_INTERMEDIATE,
        use_cuda_graph=True,
        max_num_tokens=8192,
    )


def _direct_scale_kwargs(t, m, scale_kind, duplicate=False):
    ids = torch.tensor(
        [0, 1, 2, 3, 4, 5, 6, 7, 8, _DIRECT_SCALE_EXPERTS - 1], device="cuda"
    )
    if duplicate:
        ids.zero_()
    kwargs = dict(
        x=t["x_bf16"][:m],
        w1_weight=t["w1_weight"],
        w1_weight_sf=t["w1_weight_sf"],
        w1_alpha=t["w1_alpha"],
        w2_weight=t["w2_weight"],
        w2_weight_sf=t["w2_weight_sf"],
        w2_alpha=t["w2_alpha"],
        token_selected_experts=ids.to(torch.int32).repeat(m, 1),
        token_final_scales=t["token_final_scales"][:m],
        fc2_input_scale=torch.linspace(0.7, 1.3, _DIRECT_SCALE_EXPERTS, device="cuda"),
    )
    if scale_kind == "scalar":
        kwargs["input_global_scale"] = torch.tensor(0.8, device="cuda")
        kwargs["fc2_input_scale"] = torch.tensor(0.7, device="cuda")
    elif scale_kind == "vector":
        kwargs["input_global_scale"] = torch.linspace(
            0.8, 1.2, _DIRECT_SCALE_EXPERTS, device="cuda"
        )
    return kwargs


def _direct_scale_expert_value(t, e):
    return t.flatten()[0 if t.numel() == 1 else e]


def _direct_scale_fp32_reference(kwargs, decoded):
    """FP32 logical MoE before activation rounding, using exact packed weights.

    MMA quantization divides activations by the ordinary API global scale.
    Explicit FC1 globals are folded into alpha by the wrapper, cancelling
    that divisor; legacy alpha serves both purposes. FC2 alpha stays separate.
    """
    x = kwargs["x"].float()
    ids, routing = kwargs["token_selected_experts"], kwargs["token_final_scales"]
    out = torch.zeros_like(x)
    input_gs = kwargs.get("input_global_scale", kwargs["w1_alpha"])
    for e in torch.unique(ids).tolist():
        d1 = _direct_scale_expert_value(input_gs, e)
        d2 = _direct_scale_expert_value(kwargs["fc2_input_scale"], e)
        if d1.item() == 0 or d2.item() == 0:
            continue
        alpha1 = kwargs["w1_alpha"][e]
        if "input_global_scale" in kwargs:
            alpha1 = alpha1 * d1
        uv = (x @ decoded["w1"][e].T) * (alpha1 / d1)
        activated = (
            torch.nn.functional.silu(uv[:, _DIRECT_SCALE_INTERMEDIATE:])
            * uv[:, :_DIRECT_SCALE_INTERMEDIATE]
        )
        projected = (activated @ decoded["w2"][e].T) * (kwargs["w2_alpha"][e] / d2)
        weight = (routing * (ids == e)).sum(-1, keepdim=True)
        out += projected * weight
    return out


def _direct_scale_run(moe, kwargs, backend):
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_dispatch as md

    old = md._FORCED_BACKEND
    md._FORCED_BACKEND = backend
    try:
        return moe.run(**kwargs)
    finally:
        md._FORCED_BACKEND = old


def _direct_scale_static_precise(moe, kwargs):
    # The wrapper has no fast_math argument. Keep its ordinary public scale
    # folding and prepared views, overriding only the internal reference's
    # compile option. Every case uses this same reference method.
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_dispatch as md

    original = md.launch_sm120_static_moe

    def precise_launch(**launch_kwargs):
        launch_kwargs["fast_math"] = False
        return original(**launch_kwargs)

    md.launch_sm120_static_moe = precise_launch
    try:
        return _direct_scale_run(moe, kwargs, "static")
    finally:
        md.launch_sm120_static_moe = original


def _direct_scale_inverse(t):
    return torch.where(t != 0, 1.0 / t, t)


def _direct_scale_reciprocal_call(moe, kwargs, input_recip, fc2_recip):
    # Exercise the lower-level reciprocal flag with a prepared weight view:
    # the FC1 alpha fold must remain the same as for the ordinary wrapper.
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_dispatch as md

    old = md._FORCED_BACKEND
    md._FORCED_BACKEND = "direct_micro"
    try:
        m = kwargs["x"].shape[0]
        return md.launch_sm120_static_moe(
            workspace=moe._static_workspace,
            weights=moe._weight_views,
            a=kwargs["x"],
            topk_ids=kwargs["token_selected_experts"],
            topk_weights=kwargs["token_final_scales"],
            input_gs=input_recip,
            down_input_scale=fc2_recip,
            scatter_output=moe._moe_output[:m],
            num_experts=_DIRECT_SCALE_EXPERTS,
            num_tokens=m,
            k=_DIRECT_SCALE_HIDDEN,
            n=moe._static_workspace.n,
            top_k=_DIRECT_SCALE_TOPK,
            input_scales_are_reciprocal=True,
        )
    finally:
        md._FORCED_BACKEND = old


def _direct_scale_error(actual, expected, tolerance):
    a, b = actual.detach().cpu().double(), expected.detach().cpu().double()
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    error = ((a - b).norm() / b.norm().clamp_min(1e-12)).item()
    assert error < tolerance, error


def _direct_scale_check(actual, reference, oracle):
    _direct_scale_error(actual, reference, 0.03)
    _direct_scale_error(actual, oracle, 0.35)
    _direct_scale_error(reference, oracle, 0.35)


@cute_dsl_available
@sm120_required
@cuda_13_required
@pytest.mark.parametrize(
    "m,scale_kind,duplicate",
    [(m, kind, False) for m in (1, 2, 3, 4) for kind in ("scalar", "vector", "legacy")]
    + [(4, "vector", True)],
)
def test_direct_micro_scale_contract(
    direct_scale_inputs, monkeypatch, m, scale_kind, duplicate
):
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_dispatch as md

    monkeypatch.setattr(md, "_FORCED_BACKEND", None)
    backend = None if m == 4 else "direct_micro"
    t, decoded = direct_scale_inputs
    kwargs = _direct_scale_kwargs(t, m, scale_kind, duplicate)
    actual_moe, reference_moe = _direct_scale_wrapper(), _direct_scale_wrapper()
    actual = _direct_scale_run(actual_moe, kwargs, backend).clone()
    reference = _direct_scale_static_precise(reference_moe, kwargs).clone()
    oracle = _direct_scale_fp32_reference(kwargs, decoded)
    _direct_scale_error(actual, reference, 0.03)
    _direct_scale_error(actual, oracle, 0.35)
    _direct_scale_error(reference, oracle, 0.35)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = _direct_scale_run(actual_moe, kwargs, backend)
    for _ in range(3):
        graph.replay()
        _direct_scale_error(captured, actual, 0.03)
        _direct_scale_error(captured, oracle, 0.35)

    input_recip = _direct_scale_inverse(
        kwargs.get("input_global_scale", kwargs["w1_alpha"])
    )
    fc2_recip = _direct_scale_inverse(kwargs["fc2_input_scale"])
    reciprocal = _direct_scale_reciprocal_call(
        actual_moe, kwargs, input_recip, fc2_recip
    ).clone()
    _direct_scale_error(reciprocal, actual, 0.03)
    reciprocal_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(reciprocal_graph):
        reciprocal_buffer = _direct_scale_reciprocal_call(
            actual_moe, kwargs, input_recip, fc2_recip
        )
    for _ in range(3):
        reciprocal_graph.replay()
        _direct_scale_error(reciprocal_buffer, actual, 0.03)
        _direct_scale_error(reciprocal_buffer, oracle, 0.35)

    # Change the caller tensor in place, including an active zero-scale expert.
    # The already captured graph must execute the conversion on the new values.
    fc2_scale = kwargs["fc2_input_scale"]
    original_ptr = fc2_scale.data_ptr()
    if fc2_scale.numel() == 1:
        fc2_scale.zero_()
    else:
        fc2_scale.copy_(torch.linspace(1.3, 0.7, _DIRECT_SCALE_EXPERTS, device="cuda"))
        fc2_scale[0] = 0
    assert fc2_scale.data_ptr() == original_ptr
    fc2_recip.copy_(_direct_scale_inverse(fc2_scale))
    updated = _direct_scale_run(actual_moe, kwargs, backend).clone()
    updated_reference = _direct_scale_static_precise(reference_moe, kwargs).clone()
    updated_oracle = _direct_scale_fp32_reference(kwargs, decoded)
    assert not torch.equal(actual, updated), "live scale must affect the output"
    _direct_scale_error(updated, updated_reference, 0.03)
    _direct_scale_error(updated, updated_oracle, 0.35)
    _direct_scale_error(updated_reference, updated_oracle, 0.35)
    for _ in range(3):
        for replay, buffer in (
            (graph, captured),
            (reciprocal_graph, reciprocal_buffer),
        ):
            replay.replay()
            _direct_scale_error(buffer, updated, 0.03)
            _direct_scale_error(buffer, updated_oracle, 0.35)
    if fc2_scale.numel() == 1 or duplicate:
        assert torch.count_nonzero(updated) == 0


@cute_dsl_available
@sm120_required
@cuda_13_required
@pytest.mark.parametrize("fallback", ["source_off", "w1_strided", "w2_strided"])
def test_m4_source_layout_fallback(direct_scale_inputs, monkeypatch, fallback):
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_dispatch as md

    monkeypatch.setattr(md, "_FORCED_BACKEND", None)
    t, decoded = direct_scale_inputs
    kwargs = _direct_scale_kwargs(t, 4, "vector")
    if fallback == "source_off":
        monkeypatch.setattr(md, "static_source_scales", lambda *args: False)
    else:
        key = "w1_weight" if fallback == "w1_strided" else "w2_weight"
        packed = kwargs[key]
        kwargs[key] = torch.stack((packed, torch.zeros_like(packed)), -1)[..., 0]
        assert not kwargs[key].is_contiguous()
    candidate, reference_moe = _direct_scale_wrapper(), _direct_scale_wrapper()
    actual = _direct_scale_run(candidate, kwargs, None).clone()
    # Static's compiled TMA descriptor expects contiguous packed weights.
    # Keep the candidate strided, and give the oracle the same weight values
    # in the original contiguous layout rather than testing static strides.
    reference_kwargs = dict(kwargs)
    for key in ("w1_weight", "w2_weight"):
        assert torch.equal(kwargs[key], t[key])
        reference_kwargs[key] = t[key]
    reference = _direct_scale_static_precise(reference_moe, reference_kwargs).clone()
    oracle = _direct_scale_fp32_reference(kwargs, decoded)
    _direct_scale_check(actual, reference, oracle)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = _direct_scale_run(candidate, kwargs, None)
    for _ in range(3):
        graph.replay()
        _direct_scale_check(captured, reference, oracle)
        _direct_scale_error(captured, actual, 0.03)


@cute_dsl_available
@sm120_required
@cuda_13_required
def test_m3_m4_m6_m4_shared_wrapper_graph(direct_scale_inputs, monkeypatch):
    from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_dispatch as md

    monkeypatch.setattr(md, "_FORCED_BACKEND", None)
    t, decoded = direct_scale_inputs
    kwargs = {m: _direct_scale_kwargs(t, m, "vector") for m in (3, 4, 6)}
    # Hold the same FC1/FC2 scale tensors through every warm-up and replay.
    # Distinct FC1 tensor pointers would test an unrelated folded-alpha cache.
    for m in (4, 6):
        for key in ("input_global_scale", "fc2_input_scale"):
            kwargs[m][key] = kwargs[3][key]
    candidate, reference_moe = _direct_scale_wrapper(), _direct_scale_wrapper()
    expected, oracles, eager, graphs, buffers = {}, {}, {}, {}, {}
    for m in (3, 4, 6):
        eager[m] = _direct_scale_run(candidate, kwargs[m], None).clone()
        expected[m] = _direct_scale_static_precise(reference_moe, kwargs[m]).clone()
        oracles[m] = _direct_scale_fp32_reference(kwargs[m], decoded)
        _direct_scale_check(eager[m], expected[m], oracles[m])
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            buffers[m] = _direct_scale_run(candidate, kwargs[m], None)
        graphs[m] = graph
    for _ in range(3):
        for m in (3, 4, 6, 4):
            actual = _direct_scale_run(candidate, kwargs[m], None).clone()
            _direct_scale_check(actual, expected[m], oracles[m])
            graphs[m].replay()
            _direct_scale_check(buffers[m], expected[m], oracles[m])
            _direct_scale_error(buffers[m], eager[m], 0.03)


# =============================================================================
# Unrouted (negative) expert ids
# =============================================================================


def _mask_routing(tensors: dict, pattern: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Mark unrouted slots with expert id -1, keeping a non-zero routing weight.

    The masked slots keep weight 0.5 so a pass proves the kernels skip them by
    id alone (the references skip ``expert_idx < 0`` regardless of weight); a
    kernel that routed the slot to a stale or substituted expert and applied
    the caller's weight would fail.

    ``tail`` masks every slot of the last quarter of the tokens (CUDA-graph
    padding), ``all`` masks every slot, and ``mixed`` masks alternating slots
    of every token so the remaining weights no longer sum to one.
    """
    ids = tensors["token_selected_experts"].clone()
    weights = tensors["token_final_scales"].clone()
    num_tokens, top_k = ids.shape
    if pattern == "tail":
        masked = torch.zeros_like(ids, dtype=torch.bool)
        masked[num_tokens - max(1, num_tokens // 4) :] = True
    elif pattern == "all":
        masked = torch.ones_like(ids, dtype=torch.bool)
    elif pattern == "mixed":
        assert top_k >= 2
        token = torch.arange(num_tokens, device=ids.device)[:, None]
        slot = torch.arange(top_k, device=ids.device)[None, :]
        masked = (token + slot) % 2 == 0
    else:
        raise ValueError(pattern)
    ids[masked] = -1
    weights[masked] = 0.5
    return ids, weights


def _assert_unrouted_output(
    result: torch.Tensor, expected: torch.Tensor, ids: torch.Tensor, label: str
) -> None:
    assert torch.isfinite(result).all(), f"{label}: non-finite output"
    fully_masked = (ids < 0).all(dim=1)
    if fully_masked.any():
        masked_rows = result[fully_masked]
        assert torch.equal(masked_rows, torch.zeros_like(masked_rows)), (
            f"{label}: fully unrouted tokens must produce exact zeros"
        )
    passed, percent_within, atol = check_accuracy(result, expected)
    assert passed, (
        f"{label}: {percent_within * 100:.2f}% within tolerance (atol={atol:.4f})"
    )


@cute_dsl_available
@sm120_required
@cuda_13_required
class TestUnroutedPairs:
    """A negative expert id marks an unrouted slot.

    vLLM writes -1 into the CUDA-graph padding rows of ``topk_ids``; every
    b12x backend must skip such pairs and emit exact zeros for tokens whose
    slots are all unrouted.
    """

    hidden_size = 256
    intermediate_size = 512
    num_experts = 64

    def _nvfp4_case(
        self,
        num_tokens: int,
        top_k: int,
        pattern: str,
        activation: str = "silu",
        intermediate_size: int | None = None,
    ):
        intermediate_size = intermediate_size or self.intermediate_size
        create = (
            create_relu2_moe_tensors if activation == "relu2" else create_moe_tensors
        )
        tensors = create(
            num_tokens=num_tokens,
            hidden_size=self.hidden_size,
            intermediate_size=intermediate_size,
            num_experts=self.num_experts,
            num_local_experts=self.num_experts,
            top_k=top_k,
            seed=11 + num_tokens,
        )
        ids, weights = _mask_routing(tensors, pattern)
        reference = (
            compute_reference_moe_relu2
            if activation == "relu2"
            else compute_reference_moe_fp4
        )
        weight_names = (
            ("fc1_weights", "fc2_weights")
            if activation == "relu2"
            else ("gemm1_weights", "gemm2_weights")
        )
        expected = reference(
            hidden_states=tensors["x_bf16"].float(),
            token_selected_experts=ids,
            token_final_scales=weights,
            num_tokens=num_tokens,
            num_experts=self.num_experts,
            top_k=top_k,
            hidden_size=self.hidden_size,
            intermediate_size=intermediate_size,
            fc2_input_scale=tensors["fc2_input_scale"],
            **{
                weight_names[0]: tensors["w1_weight_bf16"].float(),
                weight_names[1]: tensors["w2_weight_bf16"].float(),
            },
        )
        return tensors, ids, weights, expected

    def _run(self, tensors, ids, weights, top_k, **kwargs):
        """Run the masked routing after an unmasked call on the same shape.

        The unmasked call dirties the cached workspace, so a kernel that
        sums the scratch rows of unrouted slots cannot pass by reading a
        freshly zeroed allocation.
        """
        from flashinfer import b12x_fused_moe

        b12x_fused_moe(
            x=tensors["x_bf16"],
            w1_weight=tensors["w1_weight"],
            w1_weight_sf=tensors["w1_weight_sf"],
            w1_alpha=tensors["w1_alpha"],
            fc2_input_scale=tensors["fc2_input_scale"],
            w2_weight=tensors["w2_weight"],
            w2_weight_sf=tensors["w2_weight_sf"],
            w2_alpha=tensors["w2_alpha"],
            token_selected_experts=tensors["token_selected_experts"],
            token_final_scales=tensors["token_final_scales"],
            num_experts=self.num_experts,
            top_k=top_k,
            **kwargs,
        )
        return b12x_fused_moe(
            x=tensors["x_bf16"],
            w1_weight=tensors["w1_weight"],
            w1_weight_sf=tensors["w1_weight_sf"],
            w1_alpha=tensors["w1_alpha"],
            fc2_input_scale=tensors["fc2_input_scale"],
            w2_weight=tensors["w2_weight"],
            w2_weight_sf=tensors["w2_weight_sf"],
            w2_alpha=tensors["w2_alpha"],
            token_selected_experts=ids,
            token_final_scales=weights,
            num_experts=self.num_experts,
            top_k=top_k,
            **kwargs,
        )

    def test_compact_topk_ids_skips_unrouted(self):
        """The micro pre-pass gives unrouted pairs compact id -1."""
        from flashinfer.fused_moe.cute_dsl.blackwell_sm12x.triton_compact import (
            compact_topk_ids,
        )

        ids = torch.tensor([5, -1, 3, 5, -1, 7], dtype=torch.int32, device="cuda")
        compact = torch.empty_like(ids)
        weight_expert_ids = torch.full_like(ids, -7)
        active_expert_count = torch.zeros(1, dtype=torch.int32, device="cuda")
        compact_topk_ids(ids, compact, weight_expert_ids, active_expert_count)
        assert compact.tolist() == [0, -1, 1, 0, -1, 2]
        assert weight_expert_ids[:3].tolist() == [5, 3, 7]
        assert active_expert_count.item() == 3

    @pytest.mark.parametrize("pattern", ["tail", "all", "mixed"])
    @pytest.mark.parametrize(
        "backend,num_tokens,top_k",
        [
            ("direct_micro", 4, 4),
            ("direct_micro", 4, 32),
            ("micro", 4, 4),
            ("static", 64, 4),
            ("dynamic", 256, 4),
        ],
    )
    def test_forced_backend(
        self, monkeypatch, backend: str, num_tokens: int, top_k: int, pattern
    ):
        from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_dispatch

        monkeypatch.setattr(moe_dispatch, "_FORCED_BACKEND", backend)
        tensors, ids, weights, expected = self._nvfp4_case(num_tokens, top_k, pattern)
        result = self._run(tensors, ids, weights, top_k)
        _assert_unrouted_output(result, expected, ids, f"{backend}/{pattern}")

    @pytest.mark.parametrize("pattern", ["all", "mixed"])
    @pytest.mark.parametrize(
        "activation,intermediate_size", [("silu", 80), ("silu", 704), ("relu2", 704)]
    )
    def test_static_masked_scratch_layout(
        self, monkeypatch, activation, intermediate_size, pattern
    ):
        """Unrouted scratch rows must be cleared across retained groups and tails."""
        from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_dispatch

        monkeypatch.setattr(moe_dispatch, "_FORCED_BACKEND", "static")
        top_k = 4
        tensors, ids, weights, expected = self._nvfp4_case(
            64, top_k, pattern, activation, intermediate_size
        )
        result = self._run(tensors, ids, weights, top_k, activation=activation)
        _assert_unrouted_output(result, expected, ids, f"static/{pattern}")

    @pytest.mark.parametrize("equal_scales", [True, False])
    def test_dynamic_masked_scale_cache(self, monkeypatch, equal_scales):
        """Masked slots must preserve the known-topk per-expert scale cache."""
        from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_dispatch

        monkeypatch.setattr(moe_dispatch, "_FORCED_BACKEND", "dynamic")
        top_k = 10
        tensors, ids, weights, _ = self._nvfp4_case(
            256, top_k, "mixed", intermediate_size=320
        )
        # Include an all-masked row; the remaining rows have an invalid slot 0.
        ids[0].fill_(-1)
        scales = torch.full(
            (self.num_experts,), 0.8, dtype=torch.float32, device="cuda"
        )
        if not equal_scales:
            scales.copy_(torch.linspace(0.7, 1.3, self.num_experts, device="cuda"))
        # Valid expert IDs with zero weights provide the same logical routes,
        # without relying on the kernel's negative-ID handling for the oracle.
        expected = self._run(
            tensors,
            ids.clamp_min(0),
            weights.masked_fill(ids < 0, 0),
            top_k,
            input_global_scale=scales,
        ).clone()
        actual = self._run(
            tensors, ids, weights, top_k, input_global_scale=scales
        ).clone()
        assert torch.isfinite(actual).all()
        assert torch.count_nonzero(actual[0]).item() == 0
        relative_error = (actual.float() - expected.float()).norm() / (
            expected.float().norm().clamp_min(1e-12)
        )
        assert relative_error.item() < 0.03

    @pytest.mark.parametrize("pattern", ["tail", "all", "mixed"])
    @pytest.mark.parametrize(
        "activation,intermediate_size",
        [("silu", 640), ("relu2", 512)],
        ids=["silu-n640", "relu2-n512"],
    )
    def test_dynamic_generic_kernel(
        self, monkeypatch, activation: str, intermediate_size: int, pattern: str
    ):
        """intermediate_size > 512 or a non-gated activation takes the generic
        dynamic kernel rather than the branch-paired gated one."""
        from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_dispatch
        from flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_dynamic_kernel import (
            _GATED_OPTIMIZED_SF_VEC_SIZE,
            _GATED_OPTIMIZED_TILE_MN,
            _can_use_gated_optimized_kernel,
        )

        top_k = 4
        assert not _can_use_gated_optimized_kernel(
            activation=activation,
            sf_vec_size=_GATED_OPTIMIZED_SF_VEC_SIZE,
            mma_tiler_mn=_GATED_OPTIMIZED_TILE_MN,
            hidden_size=self.hidden_size,
            intermediate_size=intermediate_size,
            num_topk=top_k,
        )
        monkeypatch.setattr(moe_dispatch, "_FORCED_BACKEND", "dynamic")
        tensors, ids, weights, expected = self._nvfp4_case(
            256,
            top_k,
            pattern,
            activation=activation,
            intermediate_size=intermediate_size,
        )
        result = self._run(tensors, ids, weights, top_k, activation=activation)
        _assert_unrouted_output(
            result,
            expected,
            ids,
            f"dynamic generic {activation} n={intermediate_size}/{pattern}",
        )

    @pytest.mark.parametrize("activation", ["silu", "relu2", "relu2_shared_input"])
    @pytest.mark.parametrize("pattern", ["all", "mixed"])
    def test_single_token_micro(self, monkeypatch, activation: str, pattern: str):
        """num_tokens == 1 keeps a dense pair-to-expert layout in the MMA micro
        kernel, so unrouted pairs are handled inside the kernel."""
        from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_dispatch

        monkeypatch.setattr(moe_dispatch, "_FORCED_BACKEND", "micro")
        top_k = 4
        base_activation = "relu2" if activation.startswith("relu2") else "silu"
        tensors, ids, weights, expected = self._nvfp4_case(
            1, top_k, pattern, activation=base_activation
        )
        kwargs = {"activation": base_activation}
        if activation == "relu2_shared_input":
            # A scalar FC1 input scale selects the shared-input specialization.
            kwargs["input_global_scale"] = torch.ones(
                1, dtype=torch.float32, device="cuda"
            )
        result = self._run(tensors, ids, weights, top_k, **kwargs)
        _assert_unrouted_output(
            result, expected, ids, f"micro m=1 {activation}/{pattern}"
        )

    @pytest.mark.parametrize("pattern", ["tail", "mixed"])
    @pytest.mark.parametrize("num_tokens", [64, 512])
    def test_mxfp4(self, num_tokens: int, pattern: str):
        """MXFP4 shares the static and dynamic kernels (block-32 scales)."""
        hidden_size = intermediate_size = 256
        top_k = 2
        tensors = create_b12x_mxfp4_moe_tensors(
            num_tokens=num_tokens,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_experts=self.num_experts,
            num_local_experts=self.num_experts,
            top_k=top_k,
            seed=21 + num_tokens,
        )
        ids, weights = _mask_routing(tensors, pattern)
        result = self._run(tensors, ids, weights, top_k, quant_mode="mxfp4")
        expected = compute_reference_moe_mxfp4_w4a4(
            tensors["x_bf16"],
            tensors["w1_weight_bf16"],
            tensors["w2_weight_bf16"],
            ids,
            weights,
            num_experts=self.num_experts,
            top_k=top_k,
            intermediate_size=intermediate_size,
        )
        _assert_unrouted_output(
            result, expected, ids, f"mxfp4 m={num_tokens}/{pattern}"
        )

    @pytest.mark.parametrize("pattern", ["tail", "mixed"])
    @pytest.mark.parametrize("num_tokens", [4, 64])
    def test_w4a16(self, num_tokens: int, pattern: str):
        """The W4A16 route packer already drops out-of-range ids."""
        top_k = 4
        tensors, ids, weights, _ = self._nvfp4_case(num_tokens, top_k, pattern)
        expected = compute_reference_moe_fp4(
            hidden_states=tensors["x_bf16"].float(),
            gemm1_weights=tensors["w1_weight_bf16"].float(),
            gemm2_weights=tensors["w2_weight_bf16"].float(),
            token_selected_experts=ids,
            token_final_scales=weights,
            num_tokens=num_tokens,
            num_experts=self.num_experts,
            top_k=top_k,
            hidden_size=self.hidden_size,
            intermediate_size=self.intermediate_size,
            fc2_input_scale=None,
        )
        result = self._run(tensors, ids, weights, top_k, quant_mode="w4a16")
        _assert_unrouted_output(
            result, expected, ids, f"w4a16 m={num_tokens}/{pattern}"
        )

    @pytest.mark.parametrize("pattern", ["tail", "mixed"])
    def test_wrapper_cuda_graph(self, pattern: str):
        """B12xMoEWrapper covers static and dynamic workspaces under replay."""
        from flashinfer import B12xMoEWrapper

        top_k = 4
        max_num_tokens = 512
        tensors, ids, weights, _ = self._nvfp4_case(max_num_tokens, top_k, pattern)
        moe = B12xMoEWrapper(
            num_experts=self.num_experts,
            top_k=top_k,
            hidden_size=self.hidden_size,
            intermediate_size=self.intermediate_size,
            use_cuda_graph=True,
            max_num_tokens=max_num_tokens,
        )
        for num_tokens in (4, 64, max_num_tokens):
            kwargs = {
                "x": tensors["x_bf16"][:num_tokens],
                "w1_weight": tensors["w1_weight"],
                "w1_weight_sf": tensors["w1_weight_sf"],
                "w1_alpha": tensors["w1_alpha"],
                "fc2_input_scale": tensors["fc2_input_scale"],
                "w2_weight": tensors["w2_weight"],
                "w2_weight_sf": tensors["w2_weight_sf"],
                "w2_alpha": tensors["w2_alpha"],
                "token_selected_experts": ids[:num_tokens],
                "token_final_scales": weights[:num_tokens],
            }
            moe.run(**kwargs)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                result = moe.run(**kwargs)
            graph.replay()
            torch.cuda.synchronize()
            expected = compute_reference_moe_fp4(
                hidden_states=tensors["x_bf16"][:num_tokens].float(),
                gemm1_weights=tensors["w1_weight_bf16"].float(),
                gemm2_weights=tensors["w2_weight_bf16"].float(),
                token_selected_experts=ids[:num_tokens],
                token_final_scales=weights[:num_tokens],
                num_tokens=num_tokens,
                num_experts=self.num_experts,
                top_k=top_k,
                hidden_size=self.hidden_size,
                intermediate_size=self.intermediate_size,
                fc2_input_scale=tensors["fc2_input_scale"],
            )
            _assert_unrouted_output(
                result.clone(),
                expected,
                ids[:num_tokens],
                f"wrapper m={num_tokens}/{pattern}",
            )


@cute_dsl_available
@sm120_required
@cuda_13_required
class TestWorkspaceBucketing:
    """Workspace growth must not thrash kernel caches (vllm#47458).

    ``_get_cached_workspace`` replaces the cached workspace when a larger
    routed_rows arrives, and ``workspace.max_rows`` is baked into the
    static/micro kernel cache keys - so every new high-water mark used to
    invalidate all previously compiled kernels for the backend and trigger
    multi-second MLIR recompiles at serving time. Allocations are therefore
    bucketed on a power-of-two ladder (floor 128).
    """

    @pytest.fixture(autouse=True)
    def _clear_workspace_cache(self):
        # _WORKSPACE_CACHE is process-global: start empty, and release the
        # CUDA workspaces afterwards even if the test fails.
        from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_dispatch as md

        md._WORKSPACE_CACHE.clear()
        yield
        md._WORKSPACE_CACHE.clear()

    def test_bucket_ladder(self):
        from flashinfer.fused_moe.cute_dsl.blackwell_sm12x.moe_dispatch import (
            _bucket_workspace_rows,
        )

        assert _bucket_workspace_rows(1) == 128
        assert _bucket_workspace_rows(128) == 128
        assert _bucket_workspace_rows(129) == 256
        assert _bucket_workspace_rows(640) == 1024
        assert _bucket_workspace_rows(32768) == 32768

    def test_workspace_stable_within_bucket(self):
        from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_dispatch as md

        device = torch.device("cuda")
        kwargs = dict(
            backend="static",
            state_E=8,
            weight_E=8,
            k=512,
            n=256,
            num_topk=4,
            device=device,
        )
        ws_small = md._get_cached_workspace(routed_rows=4, **kwargs)
        assert ws_small.max_rows >= 128
        # Growth within the bucket must return the SAME workspace object, so
        # kernels compiled against its max_rows stay cache-valid.
        ws_mid = md._get_cached_workspace(routed_rows=128, **kwargs)
        assert ws_mid is ws_small
        # Crossing the bucket boundary is allowed to reallocate (bounded,
        # O(log) times), never once per new high-water mark.
        ws_big = md._get_cached_workspace(routed_rows=129, **kwargs)
        assert ws_big.max_rows == 256
        ws_big2 = md._get_cached_workspace(routed_rows=200, **kwargs)
        assert ws_big2 is ws_big

    def test_dynamic_workspace_not_bucketed(self):
        from flashinfer.fused_moe.cute_dsl.blackwell_sm12x import moe_dispatch as md

        kwargs = dict(
            backend="dynamic",
            state_E=8,
            weight_E=8,
            k=512,
            n=256,
            num_topk=4,
            device=torch.device("cuda"),
        )
        # The dynamic kernel does not key on max_rows, and its M-tile is
        # derived from routed_rows; bucketing 100 -> 128 rows would cross a
        # tile band and mismatch the workspace cache key on the next call.
        ws = md._get_cached_workspace(routed_rows=100, **kwargs)
        assert ws.routed_rows_capacity == 100
        assert md._get_cached_workspace(routed_rows=100, **kwargs) is ws


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
