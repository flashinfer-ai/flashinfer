"""``split_kv_headroom`` of the fa2 tensor-core decode planner.

The planner splits a request's KV into chunks while the work items per KV head stay within a budget of
``2 * num_SMs / num_kv_heads``. A batch with more query tiles than that is planned without any split, so in a batch of
many short requests and one long one, the long request's KV is read by a single CTA per head. With
``split_kv_headroom = S`` the budget becomes ``max(2 * num_SMs / num_kv_heads, num_query_tiles + S)``.
"""

import numpy as np
import pytest
import torch

import flashinfer
import flashinfer.cudnn.decode as cudnn_decode
from flashinfer.decode import fast_decode_plan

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
    (fields of PrefillPlanInfo::ToVector, scheduler.cuh)."""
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
    with pytest.raises(TypeError):
        tensor_core.plan(
            *_plan_args(problem, num_qo_heads, num_kv_heads), split_kv_headroom=8.0
        )
    cuda_core = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        _workspace(), "NHD", use_tensor_cores=False
    )
    with pytest.raises(ValueError):
        cuda_core.plan(
            *_plan_args(problem, num_qo_heads, num_kv_heads), split_kv_headroom=HEADROOM
        )
