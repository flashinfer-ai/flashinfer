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

Tests for the SM90 FP8 MoE GEMM2 (grouped GEMM + FP8 scales + fused finalize, in-kernel
output zeroing).
"""

import importlib
from typing import NamedTuple, Tuple

import pytest
import torch

from flashinfer.cute_dsl.utils import is_cute_dsl_available
from flashinfer.utils import get_compute_capability

cute_dsl_available = pytest.mark.skipif(
    not is_cute_dsl_available(), reason="Requires cute-dsl (nvidia-cutlass-dsl)"
)


def is_sm90():
    if not torch.cuda.is_available():
        return False
    return get_compute_capability(torch.device("cuda"))[0] == 9


sm90_required = pytest.mark.skipif(not is_sm90(), reason="Requires SM90 (Hopper) GPU")

OP_MODULE = (
    "flashinfer.fused_moe.cute_dsl.sm90_fp8_contiguous_grouped_gemm_finalize_fusion"
)
TILE_M = 128
FP8 = torch.float8_e4m3fn
# Element-wise tolerance against the FP32 reference on the same FP8 inputs (BF16 output,
# BF16 atomic accumulation of the top-k partial sums). Measured on H100: every element
# within 0.0032 * (1 + |ref|) (all test shapes, three seeds, three repeats).
ATOL = RTOL = 2e-2
# Written to the expert and row-limit entries of inactive tiles.
INACTIVE_TILE_POISON = 2**30


@pytest.fixture(autouse=True)
def _exact_fp32_matmul():
    """FP32 references without TF32 (the previous precision is restored after each
    test)."""
    previous_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    yield
    torch.set_float32_matmul_precision(previous_precision)


class _Case(NamedTuple):
    a: torch.Tensor
    a_scale: torch.Tensor
    w2: torch.Tensor
    w2_scale: torch.Tensor
    scales: torch.Tensor
    maps: Tuple[torch.Tensor, ...]
    row_valid: torch.Tensor
    ids: torch.Tensor
    top_k: int


def _build_case(
    num_experts,
    top_k,
    num_tokens,
    hidden,
    inter,
    num_local_experts=None,
    remote_only=False,
    seed=0,
    ids=None,
):
    """Route with moe_sort (random routing, or the expert ``ids`` given), then build FP8
    GEMM2 inputs. Padding rows of `a` and their scales and slot entries are poisoned,
    and so are the expert and row-limit entries of inactive tiles (moe_sort leaves
    those uninitialized), so reading any of them shows up as a gross output error.
    `remote_only` routes every token to experts outside the local shard."""
    from flashinfer.fused_moe.cute_dsl.moe_utils import moe_sort

    torch.manual_seed(seed)
    num_local = num_local_experts or num_experts
    first = num_local if remote_only else 0
    if ids is None:
        # distinct experts per token
        scores = torch.rand(num_tokens, num_experts - first, device="cuda")
        ids = (first + scores.topk(top_k, dim=1).indices).int()
    scales = torch.rand(num_tokens, top_k, device="cuda", dtype=torch.float32)
    if num_tokens and top_k > 1:
        # zero-weight routes must contribute nothing; slot 0 is zeroed for every third
        # token only, so every slot also carries nonzero weights
        scales[::3, 0] = 0.0
    if num_tokens:
        # the route that padding rows point at (below) has a nonzero weight
        scales[0, -1] = 0.5
    (
        tile_idx_to_expert_idx,
        tile_idx_to_mn_limit,
        _expanded_idx_to_permuted_idx,
        permuted_idx_to_expanded_idx,
        _total_padded,
        num_non_exiting_tiles,
    ) = moe_sort(
        ids,
        scales,
        num_experts=num_experts,
        top_k=top_k,
        local_expert_offset=0,
        num_local_experts=num_local,
        tile_tokens_dim=TILE_M,
    )
    permuted_m = tile_idx_to_expert_idx.numel() * TILE_M
    rows = torch.arange(permuted_m, device="cuda")
    row_tile = rows // TILE_M
    n_tiles = int(num_non_exiting_tiles.item())
    row_valid = (row_tile < n_tiles) & (
        rows
        < tile_idx_to_mn_limit.long()[
            row_tile.clamp(max=max(tile_idx_to_mn_limit.numel() - 1, 0))
        ]
    )
    # poisoned padding rows (FP8 max)
    a_f = torch.full((permuted_m, inter), 448.0, device="cuda")
    a_f[row_valid] = torch.randn(int(row_valid.sum()), inter, device="cuda").clamp_(
        -8, 8
    )
    a = a_f.to(FP8)
    # poisoned padding scales
    a_scale = torch.full((permuted_m,), 1e3, device="cuda")
    a_scale[row_valid] = torch.rand(int(row_valid.sum()), device="cuda") * 0.02 + 0.01
    p2e = permuted_idx_to_expanded_idx.clone()
    # Padding rows point at a real route with a nonzero weight (token 0, last slot):
    # they must be filtered by the tile maps, not by -1 entries or a zero weight.
    p2e[~row_valid] = top_k - 1
    t2e, t2lim = tile_idx_to_expert_idx.clone(), tile_idx_to_mn_limit.clone()
    t2e[n_tiles:] = INACTIVE_TILE_POISON
    t2lim[n_tiles:] = INACTIVE_TILE_POISON
    w2 = (
        (torch.randn(num_local, hidden, inter, device="cuda") * 2).clamp_(-8, 8).to(FP8)
    )
    w2_scale = torch.rand(num_local, hidden, device="cuda") * 0.02 + 0.04
    maps = (t2e, t2lim, p2e, num_non_exiting_tiles)
    return _Case(a, a_scale, w2, w2_scale, scales, maps, row_valid, ids, top_k)


def _reference(case):
    """out[t] = sum_j scales[t, j] * a_scale[r] * w2_scale[e] * (a[r] @ w2[e].T) in
    FP32."""
    tile_idx_to_expert_idx, _, p2e, _ = case.maps
    out = torch.zeros(
        case.scales.shape[0], case.w2.shape[1], device="cuda", dtype=torch.float32
    )
    rows = case.row_valid.nonzero().flatten()
    if rows.numel() == 0:
        return out
    expert = tile_idx_to_expert_idx.long()[rows // TILE_M]
    slot = p2e.long()[rows]
    for e in torch.unique(expert).tolist():
        mine = expert == e
        r = rows[mine]
        tok, j = slot[mine] // case.top_k, slot[mine] % case.top_k
        y = (case.a[r].float() * case.a_scale[r, None]) @ (
            case.w2[e].float() * case.w2_scale[e][:, None]
        ).T
        out.index_add_(0, tok, y * case.scales[tok, j][:, None])
    return out


def _launch(a, a_scale, w2, w2_scale, scales, maps, top_k, out=None, enable_pdl=True):
    from flashinfer.fused_moe.cute_dsl.sm90_fp8_contiguous_grouped_gemm_finalize_fusion import (
        sm90_fp8_contiguous_grouped_gemm_finalize_fusion,
    )

    if out is None:
        # NaN-filled: the kernel must zero every element it does not reduce into
        out = torch.full(
            (scales.shape[0], w2.shape[1]),
            float("nan"),
            device=a.device,
            dtype=torch.bfloat16,
        )
    return sm90_fp8_contiguous_grouped_gemm_finalize_fusion(
        a,
        w2,
        *maps,
        scales,
        out,
        a_scale=a_scale,
        w2_scale=w2_scale,
        topk=top_k,
        enable_pdl=enable_pdl,
    )


def _run(case, out=None, enable_pdl=True):
    return _launch(
        case.a,
        case.a_scale,
        case.w2,
        case.w2_scale,
        case.scales,
        case.maps,
        case.top_k,
        out=out,
        enable_pdl=enable_pdl,
    )


@cute_dsl_available
@sm90_required
@pytest.mark.parametrize(
    "hidden,inter,num_experts,top_k,num_tokens",
    [
        # resident B, K % 64 == 32 (last k-tile ends mid 64-element block), many active
        # tiles
        pytest.param(2048, 224, 64, 8, 2500, id="resident_k_tail32_many_tiles"),
        pytest.param(1536, 640, 32, 4, 777, id="streaming"),  # K > 512
        pytest.param(1024, 512, 16, 4, 1000, id="resident_four_k_tiles"),  # largest
        pytest.param(4096, 528, 8, 2, 300, id="streaming_k_tail"),
        pytest.param(1040, 208, 40, 3, 999, id="h_tail_k_tail80"),  # H % 128 != 0
        # one partial k-tile with K % 64 == 32
        pytest.param(512, 96, 8, 2, 513, id="resident_one_partial_k_tile"),
        pytest.param(136, 16, 1, 1, 1, id="one_token_one_expert_k16"),
        # the documented maximum for K <= 512: 128 N tiles, 64 column groups
        pytest.param(16384, 16, 1, 1, 64, id="max_column_groups"),
    ],
)
def test_fp8_finalize_matches_reference(hidden, inter, num_experts, top_k, num_tokens):
    case = _build_case(num_experts, top_k, num_tokens, hidden, inter)
    out = _run(case)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out.float(), _reference(case), atol=ATOL, rtol=RTOL)


@cute_dsl_available
@sm90_required
@pytest.mark.parametrize(
    "hidden,inter,num_experts,top_k,num_tokens,l2_bytes,expected",
    [
        pytest.param(
            2048, 224, 64, 8, 2500, 1 << 20, (True, 2, 2), id="resident_shallow_ring"
        ),
        pytest.param(1536, 640, 32, 4, 777, 1 << 20, (False, 2, 3), id="streaming_g2"),
        pytest.param(1536, 640, 32, 4, 777, 3 << 20, (False, 4, 3), id="streaming_g4"),
    ],
)
def test_l2_dependent_configs_match_reference(
    monkeypatch, hidden, inter, num_experts, top_k, num_tokens, l2_bytes, expected
):
    """The column-group width and the metadata ring depth depend on T and the L2 size.
    With a smaller L2 reported, test-size problems select (and run) the configurations
    that large T selects on H100, e.g. the shallow ring for T > 40,960 at K <= 512."""
    op_module = importlib.import_module(OP_MODULE)
    monkeypatch.setattr(op_module, "_l2_bytes", lambda device_index: l2_bytes)
    configs = []
    get_compiled = op_module._get_compiled_kernel

    def recording(config, *args, **kwargs):
        configs.append(config)
        return get_compiled(config, *args, **kwargs)

    monkeypatch.setattr(op_module, "_get_compiled_kernel", recording)
    case = _build_case(num_experts, top_k, num_tokens, hidden, inter)
    out = _run(case)
    assert [(c.b_resident, c.group_n, c.meta_stage) for c in configs] == [expected]
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out.float(), _reference(case), atol=ATOL, rtol=RTOL)


@cute_dsl_available
@sm90_required
def test_single_route_is_bitwise_reproducible():
    """With one route per token every output element is one BF16 add onto zero: two
    calls must agree bitwise (and match the reference)."""
    case = _build_case(64, 1, 2048, 2048, 224)
    first = _run(case).clone()
    second = _run(case)
    assert torch.equal(first.view(torch.int16), second.view(torch.int16))
    torch.testing.assert_close(first.float(), _reference(case), atol=ATOL, rtol=RTOL)


@cute_dsl_available
@sm90_required
def test_pdl_off_matches_reference():
    case = _build_case(64, 8, 1024, 2048, 224)
    out = _run(case, enable_pdl=False)
    torch.testing.assert_close(out.float(), _reference(case), atol=ATOL, rtol=RTOL)


@cute_dsl_available
@sm90_required
@pytest.mark.parametrize("num_local_experts", [32, 2])
def test_expert_parallel_shard(num_local_experts):
    """Routes to experts outside the local shard contribute nothing; tokens without
    local routes come out zero. Which routes are local is taken from the expert ids,
    not from the maps under test."""
    case = _build_case(128, 2, 257, 2048, 224, num_local_experts=num_local_experts)
    out = _run(case)
    ref = _reference(case)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out.float(), ref, atol=ATOL, rtol=RTOL)
    local = case.ids < num_local_experts
    assert int(case.row_valid.sum()) == int(local.sum())  # one row per local route
    has_local_route = local.any(dim=1)
    assert ref[has_local_route].abs().sum() > 0
    remote_only = out[~has_local_route]
    assert remote_only.numel() > 0
    assert torch.equal(
        remote_only.view(torch.int16), torch.zeros_like(remote_only).view(torch.int16)
    )


@cute_dsl_available
@sm90_required
def test_no_local_routes_gives_exact_zeros():
    """Every token routes outside the local shard: the kernel must still zero the whole
    output."""
    case = _build_case(16, 2, 300, 1024, 224, num_local_experts=4, remote_only=True)
    out = _run(case)
    assert torch.equal(out.view(torch.int16), torch.zeros_like(out).view(torch.int16))


@cute_dsl_available
@sm90_required
def test_empty_batch():
    a = torch.zeros(TILE_M, 128, device="cuda").to(FP8)
    w2 = torch.zeros(8, 256, 128, device="cuda").to(FP8)
    maps = tuple(
        torch.zeros(n, device="cuda", dtype=torch.int32) for n in (1, 1, TILE_M, 1)
    )
    scales = torch.empty(0, 2, device="cuda")
    out = torch.empty(0, 256, device="cuda", dtype=torch.bfloat16)
    returned = _launch(
        a,
        torch.ones(TILE_M, device="cuda"),
        w2,
        torch.ones(8, 256, device="cuda"),
        scales,
        maps,
        2,
        out=out,
    )
    assert returned is out


@cute_dsl_available
@sm90_required
def test_no_permuted_rows_zeroes_output():
    """P = 0 permuted rows for T > 0 tokens: out must come back zero."""
    a = torch.empty(0, 128, device="cuda").to(FP8)
    w2 = torch.zeros(8, 256, 128, device="cuda").to(FP8)
    maps = tuple(torch.zeros(n, device="cuda", dtype=torch.int32) for n in (0, 0, 0, 1))
    scales = torch.rand(5, 2, device="cuda")
    out = _launch(
        a,
        torch.empty(0, device="cuda"),
        w2,
        torch.ones(8, 256, device="cuda"),
        scales,
        maps,
        2,
    )
    assert torch.equal(out.view(torch.int16), torch.zeros_like(out).view(torch.int16))


@cute_dsl_available
@sm90_required
def test_launches_on_the_current_stream(monkeypatch):
    """A call from a side stream launches on that stream."""
    op_module = importlib.import_module(OP_MODULE)
    launch_streams = []
    get_compiled = op_module._get_compiled_kernel

    def recording(*args, **kwargs):
        kernel = get_compiled(*args, **kwargs)

        def launch(*call_args):
            launch_streams.append(
                call_args[-1]
            )  # the stream handle is the last argument
            return kernel(*call_args)

        return launch

    monkeypatch.setattr(op_module, "_get_compiled_kernel", recording)
    case = _build_case(16, 2, 300, 1024, 224)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        out = _run(case)
    side.synchronize()
    assert launch_streams == [side.cuda_stream]
    torch.testing.assert_close(out.float(), _reference(case), atol=ATOL, rtol=RTOL)


def _two_sm90_gpus():
    return (
        torch.cuda.is_available()
        and torch.cuda.device_count() >= 2
        and all(get_compute_capability(torch.device("cuda", i))[0] == 9 for i in (0, 1))
    )


@cute_dsl_available
@pytest.mark.skipif(not _two_sm90_gpus(), reason="Requires two SM90 GPUs")
def test_runs_on_the_tensors_device_and_stream(monkeypatch):
    """Tensors on cuda:1 while cuda:0 is current: the op compiles once, on cuda:1, and
    launches on cuda:1's current stream; the compiled kernel is then reused on
    cuda:0."""
    op_module = importlib.import_module(OP_MODULE)
    compile_devices, launches = [], []
    cute_compile = op_module.cute.compile
    kernel_module = (
        op_module.Sm90Fp8ContiguousGroupedGemmFinalizeFusionKernel.__module__
    )

    def recording_compile(*args, **kwargs):
        if type(getattr(args[0], "__self__", args[0])).__module__ != kernel_module:
            # not the op's kernel (e.g. CUTLASS's occupancy probe): compile it untouched
            return cute_compile(*args, **kwargs)
        compile_devices.append(torch.cuda.current_device())
        kernel = cute_compile(*args, **kwargs)

        def launch(*call_args):
            # the stream handle is the last argument
            launches.append((torch.cuda.current_device(), call_args[-1]))
            return kernel(*call_args)

        return launch

    monkeypatch.setattr(op_module, "_fp8_finalize_kernel_cache", {})
    monkeypatch.setattr(op_module.cute, "compile", recording_compile)
    with torch.cuda.device(1):
        case = _build_case(16, 2, 300, 1024, 224)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
    # side becomes cuda:1's current stream; the op is called with cuda:0 current
    with torch.cuda.stream(side), torch.cuda.device(0):
        out = _run(case)
    side.synchronize()
    with torch.cuda.device(0):
        case0 = _build_case(16, 2, 300, 1024, 224)
        out0 = _run(case0)
        stream0 = torch.cuda.current_stream().cuda_stream
    assert compile_devices == [1]
    assert launches == [(1, side.cuda_stream), (0, stream0)]
    with torch.cuda.device(1):
        torch.testing.assert_close(out.float(), _reference(case), atol=ATOL, rtol=RTOL)
    with torch.cuda.device(0):
        torch.testing.assert_close(
            out0.float(), _reference(case0), atol=ATOL, rtol=RTOL
        )


@cute_dsl_available
@sm90_required
def test_cuda_graph_replay():
    """One capture, three replays with new inputs, routing and router weights (active
    tiles high -> low -> high), each on a NaN-filled out and checked against its own
    reference."""
    num_tokens, hidden, inter, num_experts, top_k = 1024, 2048, 224, 64, 2
    concentrated = (
        torch.tensor([[0, 1]], dtype=torch.int32, device="cuda")
        .expand(num_tokens, top_k)
        .contiguous()
    )
    cases = [
        _build_case(num_experts, top_k, num_tokens, hidden, inter, seed=0),
        _build_case(
            num_experts, top_k, num_tokens, hidden, inter, seed=1, ids=concentrated
        ),
        _build_case(num_experts, top_k, num_tokens, hidden, inter, seed=2),
    ]
    # moe_sort sizes P from T, top_k and E only, so one capture serves all three
    # routings.
    assert len({case.a.shape[0] for case in cases}) == 1
    active = [int(case.maps[3].item()) for case in cases]
    assert min(active[0], active[2]) > active[1]
    static = cases[0]._replace(
        a=cases[0].a.clone(),
        a_scale=cases[0].a_scale.clone(),
        w2=cases[0].w2.clone(),
        w2_scale=cases[0].w2_scale.clone(),
        scales=cases[0].scales.clone(),
        maps=tuple(m.clone() for m in cases[0].maps),
    )
    out = torch.empty(num_tokens, hidden, device="cuda", dtype=torch.bfloat16)
    _run(static, out=out)  # compile outside the capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _run(static, out=out)
    for case in cases:
        sources = (
            case.a,
            case.a_scale,
            case.w2,
            case.w2_scale,
            case.scales,
            *case.maps,
        )
        targets = (
            static.a,
            static.a_scale,
            static.w2,
            static.w2_scale,
            static.scales,
            *static.maps,
        )
        for dst, src in zip(targets, sources, strict=True):
            dst.copy_(src)
        out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.isfinite(out).all()
        torch.testing.assert_close(out.float(), _reference(case), atol=ATOL, rtol=RTOL)


@cute_dsl_available
@sm90_required
@pytest.mark.parametrize(
    "hidden,inter,err",
    [
        (2048, 40, "multiple of 16"),
        (2052, 224, "multiple of 8"),
        (16392, 224, "column groups"),  # the first aligned H with 65 column groups
    ],
)
def test_rejects_unsupported_shapes(hidden, inter, err):
    case = _build_case(4, 1, 8, hidden, inter)
    with pytest.raises(ValueError, match=err):
        _run(case)


@cute_dsl_available
@pytest.mark.parametrize(
    "problem,err",
    [
        pytest.param(dict(num_experts=0), "at least 1", id="no_experts"),
        pytest.param(
            dict(permuted_m=64), "multiple of the moe_sort tile", id="partial_tile"
        ),
        pytest.param(dict(num_experts=2**19), "32-bit indices", id="segment_keys"),
        pytest.param(dict(num_experts=2**19 - 1), "", id="segment_keys_largest"),
        pytest.param(
            dict(num_experts=2**19, k=1024), "", id="segment_keys_streaming_has_none"
        ),
        pytest.param(
            dict(num_tokens=2**30, topk=2), "32-bit indices", id="expanded_indices"
        ),
        pytest.param(
            dict(num_tokens=2**30 - 1, topk=2), "", id="expanded_indices_largest"
        ),
        pytest.param(
            dict(num_tokens=2**31 - 32), "32-bit indices", id="zero_share_rows"
        ),
        pytest.param(dict(num_tokens=2**31 - 33), "", id="zero_share_rows_largest"),
        pytest.param(dict(permuted_m=2**31 - 256), "32-bit indices", id="prep_grid"),
        pytest.param(dict(permuted_m=2**31 - 384), "", id="prep_grid_largest"),
        pytest.param(
            dict(hidden=2**15, k=1024, num_experts=2**16),
            "32-bit indices",
            id="column_scale_offsets",
        ),
        pytest.param(
            dict(hidden=2**15, k=1024, num_experts=2**16 - 1),
            "",
            id="column_scale_offsets_largest",
        ),
        pytest.param(
            dict(hidden=2**17, k=2**14), "32-bit indices", id="weight_expert_stride"
        ),
        pytest.param(
            dict(hidden=2**17, k=2**14 - 16), "", id="weight_expert_stride_largest"
        ),
        pytest.param(
            dict(permuted_m=2**28, hidden=2**17, k=1024), "scheduler", id="scheduler"
        ),
        pytest.param(
            dict(permuted_m=2**28 - 128, hidden=2**17, k=1024),
            "",
            id="scheduler_largest",
        ),
    ],
)
def test_unsupported_reason_bounds_beyond_testable_sizes(problem, err):
    """Bounds that no test allocation reaches, checked on unsupported_reason directly at
    and just below the limit (an empty ``err`` means supported). Unlisted dimensions
    take the smallest supported problem."""
    from flashinfer.fused_moe.cute_dsl.hopper.contiguous_grouped_gemm_finalize_fusion_fp8 import (
        Sm90Fp8ContiguousGroupedGemmFinalizeFusionKernel,
        select_config,
        unsupported_reason,
    )

    dims = dict(num_tokens=1, permuted_m=128, hidden=8, k=16, num_experts=1)
    dims.update({name: v for name, v in problem.items() if name != "topk"})
    # only the column-group width and the metadata ring depth depend on it
    l2_bytes = 50 * 1024 * 1024
    config = select_config(
        dims["num_tokens"], problem.get("topk", 1), dims["k"], dims["hidden"], l2_bytes
    )
    reason = unsupported_reason(config, **dims)
    assert (err in reason) if err else reason is None
    supported = Sm90Fp8ContiguousGroupedGemmFinalizeFusionKernel.can_implement(
        config, **dims
    )
    assert supported == (not err)


def _misaligned(t):
    """A contiguous copy of ``t`` that starts one element past a 16-byte boundary."""
    size, nbytes = t.element_size(), t.numel() * t.element_size()
    buf = torch.empty(nbytes + 16, dtype=torch.uint8, device=t.device)
    return buf[size : size + nbytes].view(t.dtype).view(t.shape).copy_(t)


@cute_dsl_available
@sm90_required
@pytest.mark.parametrize(
    "bad_input,err",
    [
        ("topk", "topk must be a positive int"),
        ("topk_float", "topk must be a positive int"),
        ("topk_bool", "topk must be a positive int"),
        ("a_dtype", "must be float8_e4m3fn"),
        ("out_dtype", "out must be bfloat16"),
        ("scale_dtype", "must be float32"),
        ("int64_map", "int32"),
        ("k_mismatch", "K mismatch"),
        ("out_shape", "out shape"),
        ("a_scale_shape", "a_scale must be"),
        ("map_shape", "routing map shapes"),
        ("strided_out", "contiguous"),
        ("cpu_scale", "same CUDA device"),
        ("a_misaligned", "16-byte aligned"),
        ("w2_misaligned", "16-byte aligned"),
        ("out_misaligned", "16-byte aligned"),
    ],
)
def test_rejects_invalid_inputs(bad_input, err):
    case = _build_case(4, 2, 8, 256, 128)
    a, a_scale, w2, w2_scale = case.a, case.a_scale, case.w2, case.w2_scale
    scales, maps = case.scales, case.maps
    top_k = 2
    out = torch.empty(8, 256, device="cuda", dtype=torch.bfloat16)
    if bad_input == "topk":
        top_k, scales = 0, scales[:, :0]
    elif bad_input == "topk_float":
        top_k = 2.0
    elif bad_input == "topk_bool":
        top_k, scales = True, scales[:, :1]
    elif bad_input == "a_dtype":
        a = a.view(torch.uint8)
    elif bad_input == "out_dtype":
        out = out.float()
    elif bad_input == "scale_dtype":
        a_scale = a_scale.double()
    elif bad_input == "int64_map":
        maps = (maps[0].long(), *maps[1:])
    elif bad_input == "k_mismatch":
        w2 = w2[:, :, :-16].contiguous()
    elif bad_input == "out_shape":
        out = out[:, :-8].contiguous()
    elif bad_input == "a_scale_shape":
        a_scale = a_scale[:-1]
    elif bad_input == "map_shape":
        maps = (maps[0][:-1], *maps[1:])
    elif bad_input == "strided_out":
        out = torch.empty(256, 8, device="cuda", dtype=torch.bfloat16).t()
    elif bad_input == "cpu_scale":
        a_scale = a_scale.cpu()
    elif bad_input == "a_misaligned":
        a = _misaligned(a)
    elif bad_input == "w2_misaligned":
        w2 = _misaligned(w2)
    elif bad_input == "out_misaligned":
        out = _misaligned(out)
    with pytest.raises(ValueError, match=err):
        _launch(a, a_scale, w2, w2_scale, scales, maps, top_k, out=out)
