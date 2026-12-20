"""``split_kv_headroom`` of the fa2 tensor-core decode planner.

The planner splits a request's KV into chunks while the work items per KV head stay within a budget of
``2 * num_SMs / num_kv_heads``. A batch with more query tiles than that is planned without any split, so in a batch of
many short requests and one long one, the long request's KV is read by a single CTA per head. With
``split_kv_headroom = S`` the budget becomes ``max(2 * num_SMs / num_kv_heads, num_query_tiles + S)``.
"""

import types

import numpy as np
import pytest
import torch

import flashinfer
import flashinfer.cudnn.decode as cudnn_decode
import flashinfer.decode as decode
from flashinfer import prefill
from flashinfer.decode import fast_decode_plan
from flashinfer.utils import get_compute_capability

PAGE_SIZE = 16
HEAD_DIM = 128
DTYPE = torch.float16
HEADROOM = 8


def _budget(num_kv_heads):
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    return 2 * sms // num_kv_heads


def _problem(
    batch_size, num_qo_heads, num_kv_heads, long_at, long_len, short_len=512, seed=0
):
    g = torch.Generator(device="cpu").manual_seed(seed)
    kv_lens = [short_len] * batch_size
    kv_lens[long_at] = long_len
    pages = [(n + PAGE_SIZE - 1) // PAGE_SIZE for n in kv_lens]
    indptr = torch.tensor([0] + pages).cumsum(0).int().to(0)
    indices = torch.randperm(sum(pages), generator=g).int().to(0)
    last_page_len = torch.tensor(
        [(n - 1) % PAGE_SIZE + 1 for n in kv_lens], dtype=torch.int32, device="cuda:0"
    )
    q = torch.randn(batch_size, num_qo_heads, HEAD_DIM, generator=g).to(0, DTYPE)
    kv_data = torch.randn(
        sum(pages), 2, PAGE_SIZE, num_kv_heads, HEAD_DIM, generator=g
    ).to(0, DTYPE)
    return indptr, indices, last_page_len, q, kv_data


def _workspace():
    return torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device="cuda:0")


def _plan_args(problem, num_qo_heads, num_kv_heads):
    indptr, indices, last_page_len, _, _ = problem
    return (
        indptr,
        indices,
        last_page_len,
        num_qo_heads,
        num_kv_heads,
        HEAD_DIM,
        PAGE_SIZE,
    )


def _chunks_per_request(wrapper, batch_size):
    """KV chunks of every request in the current plan, from o_indptr in the pinned int workspace
    (fields of PrefillPlanInfo::ToVector, scheduler.cuh); 1 per request for a plan that does not split. In a split plan
    with q_len_per_req > 1 each chunk counts q_len_per_req rows."""
    info = wrapper._plan_info
    if not info[14]:  # split_kv
        return [1] * batch_size
    buf = wrapper._pin_memory_int_workspace_buffer.view(torch.uint8).numpy()
    o_indptr = buf[info[8] : info[8] + 4 * (batch_size + 1)].view(np.int32)
    return np.diff(o_indptr).tolist()


def _reference(problem, num_qo_heads, num_kv_heads):
    wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        _workspace(), "NHD", use_tensor_cores=True
    )
    wrapper.plan(
        *_plan_args(problem, num_qo_heads, num_kv_heads),
        q_data_type=DTYPE,
        kv_data_type=DTYPE,
    )
    return wrapper, wrapper.run(problem[3], problem[4])


@pytest.mark.parametrize("num_kv_heads,group_size", [(8, 4), (16, 1)])
def test_headroom_splits_the_long_request(num_kv_heads, group_size):
    num_qo_heads = num_kv_heads * group_size
    batch_size = _budget(num_kv_heads) + 4
    problem = _problem(
        batch_size, num_qo_heads, num_kv_heads, long_at=3, long_len=16384
    )

    ref_wrapper, o_ref = _reference(problem, num_qo_heads, num_kv_heads)
    # Past the budget the default plan cuts no request.
    assert _chunks_per_request(ref_wrapper, batch_size) == [1] * batch_size

    wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        _workspace(), "NHD", use_tensor_cores=True
    )
    wrapper.plan(
        *_plan_args(problem, num_qo_heads, num_kv_heads),
        q_data_type=DTYPE,
        kv_data_type=DTYPE,
        split_kv_headroom=HEADROOM,
    )
    chunks = _chunks_per_request(wrapper, batch_size)
    assert chunks[3] >= 3
    assert all(c == 1 for i, c in enumerate(chunks) if i != 3)
    assert sum(chunks) <= batch_size + HEADROOM

    o = wrapper.run(problem[3], problem[4])
    torch.testing.assert_close(o, o_ref, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("replan", ["plan", "fast_decode_plan"])
def test_headroom_cuda_graph(replan):
    num_kv_heads, num_qo_heads = 8, 32
    batch_size = _budget(num_kv_heads) + 4
    first = _problem(batch_size, num_qo_heads, num_kv_heads, long_at=0, long_len=16384)
    kv_data = first[4]

    wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        _workspace(),
        "NHD",
        use_cuda_graph=True,
        use_tensor_cores=True,
        paged_kv_indptr_buffer=torch.empty(
            batch_size + 1, dtype=torch.int32, device="cuda:0"
        ),
        paged_kv_indices_buffer=torch.empty(
            kv_data.shape[0], dtype=torch.int32, device="cuda:0"
        ),
        paged_kv_last_page_len_buffer=torch.empty(
            batch_size, dtype=torch.int32, device="cuda:0"
        ),
    )
    wrapper.plan(
        *_plan_args(first, num_qo_heads, num_kv_heads),
        q_data_type=DTYPE,
        kv_data_type=DTYPE,
        split_kv_headroom=HEADROOM,
    )
    padded_batch_size = wrapper._plan_info[0]
    assert padded_batch_size == batch_size + HEADROOM

    q = first[3].clone()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            wrapper.run(q, kv_data)
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        o = wrapper.run(q, kv_data)

    # Replay with the long request elsewhere and shorter: the plan changes, the grid does not.
    for long_at, long_len in (
        (0, 16384),
        (batch_size - 1, 9000),
        (batch_size // 2, 3000),
    ):
        problem = _problem(
            batch_size, num_qo_heads, num_kv_heads, long_at, long_len, seed=long_at + 1
        )
        problem = problem[:3] + (
            problem[3],
            kv_data[: problem[4].shape[0]].copy_(problem[4]),
        )
        if replan == "plan":
            wrapper.plan(
                *_plan_args(problem, num_qo_heads, num_kv_heads),
                q_data_type=DTYPE,
                kv_data_type=DTYPE,
                split_kv_headroom=HEADROOM,
            )
        else:
            # Under CUDA graphs fast_decode_plan does not copy the page table: like a serving engine,
            # write it into the buffers the graph reads and plan from those.
            num_pages = problem[1].numel()
            wrapper._paged_kv_indptr_buf.copy_(problem[0])
            wrapper._paged_kv_indices_buf[:num_pages].copy_(problem[1])
            wrapper._paged_kv_last_page_len_buf.copy_(problem[2])
            fast_decode_plan(
                wrapper,
                wrapper._paged_kv_indptr_buf,
                wrapper._paged_kv_indices_buf[:num_pages],
                wrapper._paged_kv_last_page_len_buf,
                num_qo_heads,
                num_kv_heads,
                HEAD_DIM,
                PAGE_SIZE,
                q_data_type=DTYPE,
                kv_data_type=DTYPE,
                split_kv_headroom=HEADROOM,
            )
        assert wrapper._plan_info[0] == padded_batch_size
        if long_len > 4096:
            assert _chunks_per_request(wrapper, batch_size)[long_at] >= 3
        q.copy_(problem[3])
        graph.replay()
        _, o_ref = _reference(problem, num_qo_heads, num_kv_heads)
        torch.testing.assert_close(o, o_ref, rtol=2e-3, atol=2e-3)


def test_headroom_zero_is_the_default():
    num_kv_heads, num_qo_heads = 8, 32
    batch_size = _budget(num_kv_heads) + 4
    problem = _problem(batch_size, num_qo_heads, num_kv_heads, long_at=1, long_len=8192)
    infos = []
    for kwargs in ({}, {"split_kv_headroom": 0}):
        wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            _workspace(), "NHD", use_tensor_cores=True
        )
        wrapper.plan(
            *_plan_args(problem, num_qo_heads, num_kv_heads),
            q_data_type=DTYPE,
            kv_data_type=DTYPE,
            **kwargs,
        )
        infos.append(list(wrapper._plan_info))
    assert infos[0] == infos[1]


def test_headroom_workspace_size_covers_the_plan():
    num_kv_heads, num_qo_heads = 8, 32
    batch_size = _budget(num_kv_heads) + 4
    problem = _problem(
        batch_size, num_qo_heads, num_kv_heads, long_at=2, long_len=16384
    )
    sizer = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        _workspace(), "NHD", use_tensor_cores=True
    )
    kwargs = dict(q_data_type=DTYPE, kv_data_type=DTYPE)
    float_default, _ = sizer.workspace_size(
        *_plan_args(problem, num_qo_heads, num_kv_heads), **kwargs
    )
    float_bytes, int_bytes = sizer.workspace_size(
        *_plan_args(problem, num_qo_heads, num_kv_heads),
        split_kv_headroom=HEADROOM,
        **kwargs,
    )
    assert float_bytes > float_default  # the split partial outputs need room
    wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        torch.empty(float_bytes, dtype=torch.uint8, device="cuda:0"),
        "NHD",
        use_tensor_cores=True,
    )
    wrapper.reset_workspace_buffer(
        torch.empty(float_bytes, dtype=torch.uint8, device="cuda:0"),
        torch.empty(int_bytes, dtype=torch.uint8, device="cuda:0"),
    )
    wrapper.plan(
        *_plan_args(problem, num_qo_heads, num_kv_heads),
        split_kv_headroom=HEADROOM,
        **kwargs,
    )
    _, o_ref = _reference(problem, num_qo_heads, num_kv_heads)
    torch.testing.assert_close(
        wrapper.run(problem[3], problem[4]), o_ref, rtol=2e-3, atol=2e-3
    )


def test_headroom_with_token_head_scales():
    """``use_token_head_sf`` moves a plan of a CUDA-core wrapper to tensor cores, where the headroom applies."""
    num_kv_heads, num_qo_heads = 8, 32
    batch_size = _budget(num_kv_heads) + 4
    problem = _problem(batch_size, num_qo_heads, num_kv_heads, long_at=1, long_len=8192)
    wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(_workspace(), "NHD")
    wrapper.plan(
        *_plan_args(problem, num_qo_heads, num_kv_heads),
        q_data_type=DTYPE,
        kv_data_type=torch.float8_e4m3fn,
        use_token_head_sf=True,
        split_kv_headroom=HEADROOM,
    )
    assert wrapper.use_tensor_cores
    assert _chunks_per_request(wrapper, batch_size)[1] >= 3


@pytest.mark.skipif(
    not cudnn_decode.CUDNN_AVAILABLE,
    reason="requires the cudnn-frontend python package (cuDNN graph backend)",
)
def test_headroom_ignored_by_cudnn():
    """``backend="cudnn"`` runs without tensor-core decode and has no fa2 planner: the headroom is accepted and
    ignored."""
    num_kv_heads, num_qo_heads = 8, 32
    problem = _problem(8, num_qo_heads, num_kv_heads, long_at=1, long_len=4096)
    outputs = []
    for headroom in (0, HEADROOM):
        wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            _workspace(), "NHD", backend="cudnn"
        )
        wrapper.plan(
            *_plan_args(problem, num_qo_heads, num_kv_heads),
            q_data_type=DTYPE,
            kv_data_type=DTYPE,
            split_kv_headroom=headroom,
        )
        assert wrapper._uses_cudnn
        outputs.append(wrapper.run(problem[3], problem[4]))
    # Not bit-for-bit: two cuDNN wrappers with the same plan can differ in the last fp16 bit here.
    torch.testing.assert_close(outputs[0], outputs[1], rtol=2e-3, atol=2e-3)


def test_headroom_rejected():
    num_kv_heads, num_qo_heads = 8, 32
    problem = _problem(4, num_qo_heads, num_kv_heads, long_at=0, long_len=1024)
    tensor_core = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        _workspace(), "NHD", use_tensor_cores=True
    )
    for bad in (-1, 2**31):
        with pytest.raises(ValueError):
            tensor_core.plan(
                *_plan_args(problem, num_qo_heads, num_kv_heads), split_kv_headroom=bad
            )
    for bad in (8.0, True, torch.tensor(8)):
        with pytest.raises(TypeError):
            tensor_core.plan(
                *_plan_args(problem, num_qo_heads, num_kv_heads), split_kv_headroom=bad
            )
    cuda_core = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        _workspace(), "NHD", use_tensor_cores=False
    )
    with pytest.raises(ValueError):
        cuda_core.plan(
            *_plan_args(problem, num_qo_heads, num_kv_heads), split_kv_headroom=HEADROOM
        )


def test_headroom_accepts_numpy_integers():
    num_kv_heads, num_qo_heads = 8, 32
    batch_size = _budget(num_kv_heads) + 4
    problem = _problem(
        batch_size, num_qo_heads, num_kv_heads, long_at=3, long_len=16384
    )
    infos = []
    for headroom in (HEADROOM, np.int64(HEADROOM), np.int32(HEADROOM)):
        wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            _workspace(), "NHD", use_tensor_cores=True
        )
        wrapper.plan(
            *_plan_args(problem, num_qo_heads, num_kv_heads),
            q_data_type=DTYPE,
            kv_data_type=DTYPE,
            split_kv_headroom=headroom,
        )
        infos.append(list(wrapper._plan_info))
    assert infos[0] == infos[1] == infos[2]
    assert infos[0][14]  # split_kv


@pytest.mark.parametrize(
    "entry", ["plan", "plan_cuda_graph", "workspace_size", "fast_decode_plan"]
)
def test_headroom_refused_for_head_dims_the_merge_lacks(entry, monkeypatch):
    """A split plan merges its chunks with VariableLengthMergeStates, which has head_dim 64/128/256/512 only, so with
    head_dim 192 (a valid fa2 head dim) the headroom is refused at plan time: before the fa2 module is built (the
    module getter is replaced, nothing is compiled) and before the wrapper's CUDA-graph page-table buffers change."""
    num_kv_heads, num_qo_heads, head_dim = 8, 32, 192
    indptr, indices, last_page_len, _, _ = _problem(
        4, num_qo_heads, num_kv_heads, long_at=0, long_len=1600
    )
    graph = entry in ("plan_cuda_graph", "fast_decode_plan")
    buffers = {}
    if graph:
        buffers = dict(
            use_cuda_graph=True,
            paged_kv_indptr_buffer=torch.full(
                (5,), -1, dtype=torch.int32, device="cuda:0"
            ),
            paged_kv_indices_buffer=torch.full(
                (indices.numel(),), -1, dtype=torch.int32, device="cuda:0"
            ),
            paged_kv_last_page_len_buffer=torch.full(
                (4,), -1, dtype=torch.int32, device="cuda:0"
            ),
        )
    wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        _workspace(), "NHD", use_tensor_cores=True, **buffers
    )
    args = (
        indptr,
        indices,
        last_page_len,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        PAGE_SIZE,
    )
    headrooms = []  # split_kv_headroom of every fa2 plan()/workspace_size() call that got through
    fake = types.SimpleNamespace(
        plan=lambda *a: headrooms.append(a[-1]) or [4, 4, 0, 16] + [0] * 11,
        workspace_size=lambda *a: headrooms.append(a[-1]) or (0, 0),
    )
    monkeypatch.setattr(decode, "get_batch_prefill_module", lambda *a: fake)
    if entry == "fast_decode_plan":
        wrapper.plan(*args, q_data_type=DTYPE, split_kv_headroom=0)
    with pytest.raises(ValueError, match="head_dim=192"):
        if entry == "fast_decode_plan":
            fast_decode_plan(
                wrapper, *args, q_data_type=DTYPE, split_kv_headroom=HEADROOM
            )
        else:
            method = "workspace_size" if entry == "workspace_size" else "plan"
            getattr(wrapper, method)(
                *args, q_data_type=DTYPE, split_kv_headroom=HEADROOM
            )
    assert headrooms == ([0] if entry == "fast_decode_plan" else [])
    if entry == "plan_cuda_graph":
        assert (wrapper._paged_kv_indptr_buf == -1).all()
    # Where the headroom is ignored, it is not refused.
    eager = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        _workspace(), "NHD", use_tensor_cores=True
    )
    eager.plan(
        *args, q_data_type=DTYPE, split_kv_headroom=HEADROOM, disable_split_kv=True
    )
    assert headrooms[-1] == HEADROOM


FROZEN = "split_kv_headroom is part of the frozen cudagraph shape"


def _headroom(value):
    # None: the caller leaves the keyword out (its default, 0)
    return {} if value is None else {"split_kv_headroom": value}


def _graph_wrapper(batch_size, num_pages, float_workspace_bytes=256 * 1024 * 1024):
    return flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        torch.empty(float_workspace_bytes, dtype=torch.uint8, device="cuda:0"),
        "NHD",
        use_cuda_graph=True,
        use_tensor_cores=True,
        paged_kv_indptr_buffer=torch.empty(
            batch_size + 1, dtype=torch.int32, device="cuda:0"
        ),
        paged_kv_indices_buffer=torch.empty(
            num_pages, dtype=torch.int32, device="cuda:0"
        ),
        paged_kv_last_page_len_buffer=torch.empty(
            batch_size, dtype=torch.int32, device="cuda:0"
        ),
    )


def _fast_replan(wrapper, problem, num_qo_heads, num_kv_heads, **kwargs):
    # Under CUDA graphs fast_decode_plan does not copy the page table: plan from the buffers the graph reads.
    num_pages = problem[1].numel()
    fast_decode_plan(
        wrapper,
        wrapper._paged_kv_indptr_buf,
        wrapper._paged_kv_indices_buf[:num_pages],
        wrapper._paged_kv_last_page_len_buf,
        num_qo_heads,
        num_kv_heads,
        HEAD_DIM,
        PAGE_SIZE,
        q_data_type=DTYPE,
        kv_data_type=DTYPE,
        **kwargs,
    )


@pytest.mark.parametrize("replan", ["plan", "fast_decode_plan"])
@pytest.mark.parametrize(
    "captured,other",
    [
        ({"split_kv_headroom": HEADROOM}, {"split_kv_headroom": HEADROOM + 1}),
        ({"split_kv_headroom": HEADROOM}, {}),
        ({}, {"split_kv_headroom": HEADROOM}),
        (
            {"split_kv_headroom": HEADROOM},
            {"split_kv_headroom": HEADROOM, "disable_split_kv": True},
        ),
        (
            {"split_kv_headroom": HEADROOM, "disable_split_kv": True},
            {"split_kv_headroom": HEADROOM},
        ),
    ],
    ids=["8->9", "8->omitted", "omitted->8", "8->8+disable", "8+disable->8"],
)
def test_headroom_is_frozen_in_cuda_graph(replan, captured, other):
    """The headroom the planner takes sets the grid and the workspace layout a graph captures: a replan that changes
    it, with another value (leaving it out passes 0) or by toggling disable_split_kv, is refused before it touches the
    plan, the workspace or the graph buffers, and the captured settings replan as before."""
    num_kv_heads, num_qo_heads = 8, 32
    batch_size = _budget(num_kv_heads) + 4
    first = _problem(batch_size, num_qo_heads, num_kv_heads, long_at=0, long_len=16384)
    kv_data = first[4]
    wrapper = _graph_wrapper(batch_size, kv_data.shape[0])
    wrapper.plan(
        *_plan_args(first, num_qo_heads, num_kv_heads),
        q_data_type=DTYPE,
        kv_data_type=DTYPE,
        **captured,
    )
    q = first[3].clone()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            wrapper.run(q, kv_data)
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        o = wrapper.run(q, kv_data)
    graph.replay()
    _, o_ref = _reference(first, num_qo_heads, num_kv_heads)
    torch.testing.assert_close(o, o_ref, rtol=2e-3, atol=2e-3)
    o_first = o.clone()
    plan_info = list(wrapper._plan_info)
    int_workspace = wrapper._int_workspace_buffer.clone()
    graph_buffers = (
        wrapper._paged_kv_indptr_buf,
        wrapper._paged_kv_indices_buf,
        wrapper._paged_kv_last_page_len_buf,
    )
    saved = [b.clone() for b in graph_buffers]

    second = _problem(
        batch_size,
        num_qo_heads,
        num_kv_heads,
        long_at=batch_size - 1,
        long_len=9000,
        seed=1,
    )
    with pytest.raises(ValueError, match=FROZEN):
        if replan == "plan":
            wrapper.plan(
                *_plan_args(second, num_qo_heads, num_kv_heads),
                q_data_type=DTYPE,
                kv_data_type=DTYPE,
                **other,
            )
        else:
            _fast_replan(wrapper, first, num_qo_heads, num_kv_heads, **other)
    assert list(wrapper._plan_info) == plan_info
    assert torch.equal(wrapper._int_workspace_buffer, int_workspace)
    for b, before in zip(graph_buffers, saved, strict=True):
        assert torch.equal(b, before)
    o.fill_(float("nan"))
    graph.replay()
    torch.testing.assert_close(o, o_first, rtol=0, atol=0)

    # The frozen value replans and replays as before.
    second = second[:4] + (kv_data[: second[4].shape[0]].copy_(second[4]),)
    if replan == "plan":
        wrapper.plan(
            *_plan_args(second, num_qo_heads, num_kv_heads),
            q_data_type=DTYPE,
            kv_data_type=DTYPE,
            **captured,
        )
    else:
        num_pages = second[1].numel()
        wrapper._paged_kv_indptr_buf.copy_(second[0])
        wrapper._paged_kv_indices_buf[:num_pages].copy_(second[1])
        wrapper._paged_kv_last_page_len_buf.copy_(second[2])
        _fast_replan(wrapper, second, num_qo_heads, num_kv_heads, **captured)
    assert wrapper._plan_info[0] == plan_info[0]
    q.copy_(second[3])
    graph.replay()
    _, o_ref = _reference(second, num_qo_heads, num_kv_heads)
    torch.testing.assert_close(o, o_ref, rtol=2e-3, atol=2e-3)


def test_graph_without_headroom_may_toggle_disable_split_kv():
    """Without a headroom the freeze adds nothing: disable_split_kv may change between plans of a graph as on main
    (where that is only safe past the budget, as here: both plans are unsplit). Plan only."""
    num_kv_heads, num_qo_heads = 8, 32
    batch_size = _budget(num_kv_heads) + 4
    problem = _problem(
        batch_size, num_qo_heads, num_kv_heads, long_at=0, long_len=16384
    )
    args = _plan_args(problem, num_qo_heads, num_kv_heads)
    wrapper = _graph_wrapper(batch_size, problem[1].numel())
    for kwargs in ({}, {"disable_split_kv": True}, {}, {"split_kv_headroom": 0}):
        wrapper.plan(*args, q_data_type=DTYPE, kv_data_type=DTYPE, **kwargs)
        assert wrapper._plan_info[0] == batch_size
        assert not wrapper._plan_info[14]  # split_kv


def test_headroom_freeze_reads_fixed_split_size_as_the_planner_does():
    """The planner reads fixed_split_size as int32, so 2**32 - 1 is -1 there and does not turn the headroom off; the
    freeze must see the same headroom. Plan only."""
    num_kv_heads, num_qo_heads = 8, 32
    batch_size = _budget(num_kv_heads) + 4
    problem = _problem(
        batch_size, num_qo_heads, num_kv_heads, long_at=0, long_len=16384
    )
    args = _plan_args(problem, num_qo_heads, num_kv_heads)
    wrapper = _graph_wrapper(batch_size, problem[1].numel())
    wrapper.plan(
        *args,
        q_data_type=DTYPE,
        kv_data_type=DTYPE,
        split_kv_headroom=HEADROOM,
        fixed_split_size=2**32 - 1,
    )
    assert (
        wrapper._plan_info[0] == batch_size + HEADROOM
    )  # the planner took the headroom
    with pytest.raises(ValueError, match=FROZEN):
        wrapper.plan(*args, q_data_type=DTYPE, kv_data_type=DTYPE)


def test_headroom_failed_plan_does_not_freeze():
    """Only a plan that succeeds freezes the value: here the first plan cannot fit its split partial outputs."""
    num_kv_heads, num_qo_heads = 8, 32
    batch_size = _budget(num_kv_heads) + 4
    problem = _problem(
        batch_size, num_qo_heads, num_kv_heads, long_at=0, long_len=16384
    )
    args = _plan_args(problem, num_qo_heads, num_kv_heads)
    # The headroom-0 plan of a batch past the budget needs no float workspace; the split one does.
    wrapper = _graph_wrapper(batch_size, problem[1].numel(), float_workspace_bytes=1024)
    with pytest.raises(RuntimeError):
        wrapper.plan(
            *args, q_data_type=DTYPE, kv_data_type=DTYPE, split_kv_headroom=HEADROOM
        )
    wrapper.plan(*args, q_data_type=DTYPE, kv_data_type=DTYPE)
    with pytest.raises(ValueError, match=FROZEN):
        wrapper.plan(
            *args, q_data_type=DTYPE, kv_data_type=DTYPE, split_kv_headroom=HEADROOM
        )


@pytest.mark.parametrize("replan", ["plan", "fast_decode_plan"])
def test_headroom_may_change_between_eager_plans(replan):
    num_kv_heads, num_qo_heads = 8, 32
    batch_size = _budget(num_kv_heads) + 4
    problem = _problem(
        batch_size, num_qo_heads, num_kv_heads, long_at=3, long_len=16384
    )
    _, o_ref = _reference(problem, num_qo_heads, num_kv_heads)
    wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        _workspace(), "NHD", use_tensor_cores=True
    )
    wrapper.plan(
        *_plan_args(problem, num_qo_heads, num_kv_heads),
        q_data_type=DTYPE,
        kv_data_type=DTYPE,
        split_kv_headroom=HEADROOM,
    )
    for headroom in (HEADROOM + 1, None, HEADROOM, 0):
        if replan == "plan":
            wrapper.plan(
                *_plan_args(problem, num_qo_heads, num_kv_heads),
                q_data_type=DTYPE,
                kv_data_type=DTYPE,
                **_headroom(headroom),
            )
        else:
            fast_decode_plan(
                wrapper,
                *_plan_args(problem, num_qo_heads, num_kv_heads),
                q_data_type=DTYPE,
                kv_data_type=DTYPE,
                **_headroom(headroom),
            )
        chunks = _chunks_per_request(wrapper, batch_size)
        assert (chunks[3] >= 3) == bool(headroom), (headroom, chunks)
        torch.testing.assert_close(
            wrapper.run(problem[3], problem[4]), o_ref, rtol=2e-3, atol=2e-3
        )


@pytest.mark.parametrize("replan", ["plan", "fast_decode_plan"])
def test_headroom_ignored_by_xqa_fallback_plan(monkeypatch, replan):
    """An XQA MTP route keeps an FA2 plan for the calls XQA cannot serve; the headroom does not reach it (XQA takes
    uniform batches only, so it would only add workspace). The route is the real policy evaluated as on SM90; plan
    only, nothing is launched."""
    real_cc = decode.get_compute_capability
    for name in ("_is_xqa_mtp_decode_supported", "_xqa_mtp_decode_has_measured_shape"):
        policy = getattr(decode, name)

        def as_sm90(*args, _policy=policy, **kwargs):
            monkeypatch.setattr(decode, "get_compute_capability", lambda device: (9, 0))
            try:
                return _policy(*args, **kwargs)
            finally:
                monkeypatch.setattr(decode, "get_compute_capability", real_cc)

        monkeypatch.setattr(decode, name, as_sm90)
    monkeypatch.setattr(
        decode,
        "xqa_batch_decode_with_kv_cache",
        lambda **kwargs: pytest.fail("plan only"),
    )
    batch, q_len, pages = (
        64,
        8,
        512,
    )  # a measured XQA shape: kv_len 8192, more query tiles than the split budget
    indptr = torch.arange(batch + 1, dtype=torch.int32) * pages
    indices = torch.arange(batch * pages, dtype=torch.int32)
    last = torch.full((batch,), 16, dtype=torch.int32)
    options = dict(q_len_per_req=q_len, q_data_type=DTYPE, kv_data_type=DTYPE)
    infos = []
    for headroom in (0, HEADROOM):
        wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            # holds the headroom-0 fallback plan (no float scratch), not a split one (18 MiB here)
            torch.zeros(16 * 1024 * 1024, dtype=torch.uint8, device="cuda:0"),
            "NHD",
            use_cuda_graph=True,
            use_tensor_cores=True,
            paged_kv_indptr_buffer=torch.empty(
                batch + 1, dtype=torch.int32, device="cuda:0"
            ),
            paged_kv_indices_buffer=torch.empty(
                batch * pages, dtype=torch.int32, device="cuda:0"
            ),
            paged_kv_last_page_len_buffer=torch.empty(
                batch, dtype=torch.int32, device="cuda:0"
            ),
        )
        wrapper.plan(
            indptr,
            indices,
            last,
            32,
            8,
            HEAD_DIM,
            PAGE_SIZE,
            split_kv_headroom=headroom,
            **options,
        )
        assert wrapper._use_xqa_mtp_decode
        if replan == "fast_decode_plan":
            fast_decode_plan(
                wrapper,
                indptr,
                indices,
                last,
                32,
                8,
                HEAD_DIM,
                PAGE_SIZE,
                split_kv_headroom=headroom,
                **options,
            )
        infos.append(list(wrapper._plan_info))
    assert infos[0] == infos[1]
    assert not infos[1][14]  # split_kv


@pytest.mark.parametrize("use_cuda_graph", [False, True])
def test_headroom_ignored_where_nvfp4_split_kv_is_gated(monkeypatch, use_cuda_graph):
    """Where the prefill wrappers disable split-KV of an NVFP4 cache (SM120/SM121, prefill._NVFP4_SPLIT_KV_BROKEN_ARCHS),
    the headroom does not split one either. The gate is pointed at this GPU's arch so the test runs anywhere; plan
    only."""
    monkeypatch.setattr(
        prefill,
        "_NVFP4_SPLIT_KV_BROKEN_ARCHS",
        (get_compute_capability(torch.device("cuda:0")),),
    )
    num_kv_heads, num_qo_heads = 8, 32
    batch_size = _budget(num_kv_heads) + 4
    problem = _problem(
        batch_size, num_qo_heads, num_kv_heads, long_at=3, long_len=16384
    )
    args = _plan_args(problem, num_qo_heads, num_kv_heads)
    nvfp4 = dict(q_data_type=DTYPE, kv_data_type=torch.uint8)
    graph_buffers = {}
    if use_cuda_graph:
        graph_buffers = dict(
            use_cuda_graph=True,
            paged_kv_indptr_buffer=torch.empty_like(problem[0]),
            paged_kv_indices_buffer=torch.empty_like(problem[1]),
            paged_kv_last_page_len_buffer=torch.empty_like(problem[2]),
        )
    wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        _workspace(), "NHD", use_tensor_cores=True, **graph_buffers
    )
    # workspace_size() follows plan(): no split, so no room for partial outputs
    assert wrapper.workspace_size(
        *args, split_kv_headroom=HEADROOM, **nvfp4
    ) == wrapper.workspace_size(*args, **nvfp4)
    wrapper.plan(*args, split_kv_headroom=HEADROOM, **nvfp4)
    assert _chunks_per_request(wrapper, batch_size) == [1] * batch_size
    assert (
        wrapper._plan_info[0] == batch_size
    )  # the grid of a graph is not widened either
    if use_cuda_graph:
        num_pages = problem[1].numel()
        fast_decode_plan(
            wrapper,
            wrapper._paged_kv_indptr_buf,
            wrapper._paged_kv_indices_buf[:num_pages],
            wrapper._paged_kv_last_page_len_buf,
            *args[3:],
            split_kv_headroom=HEADROOM,
            **nvfp4,
        )
    else:
        fast_decode_plan(wrapper, *args, split_kv_headroom=HEADROOM, **nvfp4)
        assert _chunks_per_request(wrapper, batch_size) == [1] * batch_size
        # The replan reuses the NVFP4 module of the last plan(), so it gates on that cache even when the caller
        # does not restate kv_data_type (it then defaults to the query dtype).
        fast_decode_plan(wrapper, *args, split_kv_headroom=HEADROOM, q_data_type=DTYPE)
    assert _chunks_per_request(wrapper, batch_size) == [1] * batch_size
    assert wrapper._plan_info[0] == batch_size

    # control: with the gate pointed away the same NVFP4 plan is split, so it is the gate that keeps it whole
    monkeypatch.setattr(prefill, "_NVFP4_SPLIT_KV_BROKEN_ARCHS", ())
    control = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        _workspace(), "NHD", use_tensor_cores=True
    )
    assert (
        control.workspace_size(*args, split_kv_headroom=HEADROOM, **nvfp4)[0]
        > control.workspace_size(*args, **nvfp4)[0]
    )
    control.plan(*args, split_kv_headroom=HEADROOM, **nvfp4)
    assert _chunks_per_request(control, batch_size)[3] >= 3


def test_headroom_not_refused_where_the_nvfp4_gate_ignores_it(monkeypatch):
    """Under the NVFP4 gate the planner never gets the headroom, so a head dim the merge kernel lacks is not a reason
    to refuse it (plan only, with the module getter replaced: nothing is compiled)."""
    monkeypatch.setattr(
        prefill,
        "_NVFP4_SPLIT_KV_BROKEN_ARCHS",
        (get_compute_capability(torch.device("cuda:0")),),
    )
    num_kv_heads, num_qo_heads, head_dim = 8, 32, 192
    indptr, indices, last_page_len, _, _ = _problem(
        4, num_qo_heads, num_kv_heads, long_at=0, long_len=1600
    )
    args = (
        indptr,
        indices,
        last_page_len,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        PAGE_SIZE,
    )
    headrooms = []
    fake = types.SimpleNamespace(
        plan=lambda *a: headrooms.append(a[-1]) or [4, 4, 0, 16] + [0] * 11,
        workspace_size=lambda *a: headrooms.append(a[-1]) or (0, 0),
    )
    monkeypatch.setattr(decode, "get_batch_prefill_module", lambda *a: fake)
    wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        _workspace(), "NHD", use_tensor_cores=True
    )
    nvfp4 = dict(
        q_data_type=DTYPE, kv_data_type=torch.uint8, split_kv_headroom=HEADROOM
    )
    wrapper.workspace_size(*args, **nvfp4)
    wrapper.plan(*args, **nvfp4)
    fast_decode_plan(wrapper, *args, **nvfp4)
    assert headrooms == [0, 0, 0]


def test_headroom_reaches_multi_token_fa2_plans():
    """Off the XQA route (here an eager wrapper, which XQA never takes), multi-token decode keeps the headroom: the
    XQA case is the only q_len_per_req > 1 plan that ignores it. Plan only."""
    num_kv_heads, num_qo_heads, q_len = 8, 32, 2
    batch_size = _budget(num_kv_heads) + 4
    problem = _problem(
        batch_size, num_qo_heads, num_kv_heads, long_at=3, long_len=16384
    )
    rows = []
    for headroom in (0, HEADROOM):
        wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            _workspace(), "NHD", use_tensor_cores=True
        )
        wrapper.plan(
            *_plan_args(problem, num_qo_heads, num_kv_heads),
            q_data_type=DTYPE,
            kv_data_type=DTYPE,
            q_len_per_req=q_len,
            split_kv_headroom=headroom,
        )
        assert not wrapper._use_xqa_mtp_decode
        rows.append(_chunks_per_request(wrapper, batch_size)[3])
    assert rows[0] == 1  # the default plan does not split
    assert rows[1] >= q_len * 3  # q_len rows per chunk
