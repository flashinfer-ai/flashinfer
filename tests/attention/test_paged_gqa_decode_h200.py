# SPDX-License-Identifier: Apache-2.0

import math

import pytest
import torch

import flashinfer
from flashinfer.utils import get_device_name, get_device_sm_count, is_sm90a_supported


def _require_h200():
    device = torch.device("cuda")
    if not (
        torch.cuda.is_available()
        and is_sm90a_supported(device)
        and "H200" in get_device_name(device)
        and get_device_sm_count(device) == 132
    ):
        pytest.skip("requires a full H200")
    pytest.importorskip("triton")


def _inputs():
    # Exercise both sides of a split boundary and a partial seventh split.
    torch.manual_seed(123)
    lengths = [511, 512, 513, 514, 515, 516, 517, 3105] * 8
    ptr = torch.tensor([0] + lengths, dtype=torch.int32).cumsum(0, dtype=torch.int32)
    total = sum(lengths)
    ids = torch.randperm(total, device="cuda", dtype=torch.int32) + 1
    q = torch.randn(64, 32, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(total + 1, 1, 8, 128, device="cuda", dtype=q.dtype)
    v = torch.randn_like(k)
    v[0].fill_(float("nan"))  # Unreferenced pages must not affect tail tiles.
    return q, k, v, ptr, ids


def _plan(wrapper, ptr, ids, **kwargs):
    wrapper.plan(
        ptr,
        ids,
        torch.ones_like(ptr[1:]),
        32,
        8,
        128,
        1,
        q_data_type=torch.bfloat16,
        sm_scale=0.1,
        **kwargs,
    )


def _check(q, k, v, ptr, ids, out, lse):
    # Compute independently in FP32, including the base-two log normalizer.
    refs, logs = [], []
    for i, (a, b) in enumerate(zip(ptr.tolist()[:-1], ptr.tolist()[1:], strict=True)):
        pages = ids[a:b].long()
        query = q[i].float().reshape(8, 4, 128)
        score = (query @ k[pages, 0].float().permute(1, 2, 0)) * 0.1
        refs.append(
            (score.softmax(-1) @ v[pages, 0].float().transpose(0, 1)).reshape(32, 128)
        )
        logs.append(score.logsumexp(-1).reshape(32) / math.log(2))
    torch.testing.assert_close(out.float(), torch.stack(refs), rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(lse, torch.stack(logs), rtol=1e-4, atol=1e-4)


def test_h200_split_decode_replay_and_replan():
    _require_h200()
    q, k, v, ptr, ids = _inputs()
    buf = torch.empty(128 << 20, device="cuda", dtype=torch.uint8)
    wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(buf, use_tensor_cores=True)
    _plan(wrapper, ptr, ids)
    assert wrapper._h200_gqa is not None
    out = torch.empty_like(q)
    lse = torch.empty(q.shape[:2], device="cuda", dtype=torch.float32)

    def run():
        return wrapper.run(q, (k, v), return_lse=True, out=out, lse=lse)

    route = wrapper._h200_gqa
    with pytest.raises(ValueError, match="v_sf_swizzled"):
        _plan(wrapper, ptr, ids, v_sf_swizzled=True)
    assert wrapper._h200_gqa is route
    run()
    _check(q, k, v, ptr, ids, out, lse)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    q.normal_()
    k.normal_()
    v.normal_()
    out.fill_(float("nan"))
    lse.fill_(float("nan"))
    graph.replay()
    _check(q, k, v, ptr, ids, out, lse)

    # Fallback remains usable after the split path has written the workspace.
    strided = torch.empty_like(q).repeat_interleave(2, -2)[:, ::2, :]
    strided.copy_(q)
    _check(strided, k, v, ptr, ids, *wrapper.run(strided, (k, v), return_lse=True))
    _plan(wrapper, ptr, ids, fixed_split_size=896)
    assert wrapper._h200_gqa is None
    _check(q, k, v, ptr, ids, *run())
    _plan(wrapper, ptr, ids)
    assert wrapper._h200_gqa is not None
    _plan(wrapper, ptr[:17], ids[: int(ptr[16])])
    assert wrapper._h200_gqa is None


def test_h200_split_decode_fast_replan():
    _require_h200()
    q, k, v, ptr, ids = _inputs()
    buf = torch.empty(128 << 20, device="cuda", dtype=torch.uint8)
    wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(buf, use_tensor_cores=True)
    _plan(wrapper, ptr, ids)
    route = wrapper._h200_gqa
    assert route is not None

    def fast_plan(q_len):
        flashinfer.fast_decode_plan(
            wrapper,
            ptr.to(q.device),
            ids,
            torch.ones_like(ptr[1:], device=q.device),
            32,
            8,
            128,
            1,
            q_data_type=q.dtype,
            sm_scale=0.1,
            q_len_per_req=q_len,
        )

    with pytest.raises(ValueError, match="q_len_per_req"):
        fast_plan(0)
    assert wrapper._h200_gqa is route
    _check(q, k, v, ptr, ids, *wrapper.run(q, (k, v), return_lse=True))

    fast_plan(1)
    assert wrapper._h200_gqa is None
    _check(q, k, v, ptr, ids, *wrapper.run(q, (k, v), return_lse=True))


@pytest.mark.parametrize(
    "backend,kwargs",
    [
        ("fa2", {}),
        ("auto", {"disable_split_kv": True}),
        ("auto", {"window_left": 128}),
    ],
)
def test_h200_split_decode_fallback(backend, kwargs):
    _require_h200()
    _, _, _, ptr, ids = _inputs()
    buf = torch.empty(128 << 20, device="cuda", dtype=torch.uint8)
    wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        buf, use_tensor_cores=True, backend=backend
    )
    _plan(wrapper, ptr, ids, **kwargs)
    assert wrapper._h200_gqa is None
