# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""backend="auto" on the decode wrapper resolving to trtllm-gen on SM100 / SM103."""

import math

import pytest
import torch

from flashinfer.decode import (
    BatchDecodeWithPagedKVCacheWrapper,
    _auto_decode_prefers_trtllm_gen,
    fast_decode_plan,
)
from flashinfer.utils import get_compute_capability

BF16 = torch.bfloat16


def _rule(**kw):
    args = dict(
        compute_capability=(10, 0),
        q_data_type=BF16,
        kv_data_type=BF16,
        o_data_type=BF16,
        head_dim=128,
        num_qo_heads=32,
        num_kv_heads=8,
        page_size=64,
        pos_encoding_mode="NONE",
        window_left=-1,
        logits_soft_cap=0.0,
        q_len_per_req=1,
        override="",
    )
    args.update(kw)
    return _auto_decode_prefers_trtllm_gen(**args)


@pytest.mark.cpu_only
@pytest.mark.parametrize("cc", [(10, 0), (10, 3)])
@pytest.mark.parametrize("page_size", [16, 64])
@pytest.mark.parametrize("q_len_per_req", [1, 2, 4])
def test_rule_takes_measured_points(cc, page_size, q_len_per_req):
    assert _rule(
        compute_capability=cc, page_size=page_size, q_len_per_req=q_len_per_req
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "change",
    [
        dict(override="0"),
        dict(compute_capability=(9, 0)),
        dict(compute_capability=(12, 0)),
        dict(
            q_data_type=torch.float16,
            kv_data_type=torch.float16,
            o_data_type=torch.float16,
        ),
        dict(kv_data_type=torch.float8_e4m3fn),
        dict(page_size=32),
        dict(head_dim=256, num_qo_heads=32, num_kv_heads=8),
        dict(num_qo_heads=8, num_kv_heads=8),
        dict(q_len_per_req=5),
        dict(head_dim=64, num_qo_heads=64, num_kv_heads=8, q_len_per_req=2),
        dict(pos_encoding_mode="ROPE_LLAMA"),
        dict(window_left=1024),
        dict(logits_soft_cap=30.0),
        dict(fixed_split_size=256),
        dict(disable_split_kv=True),
    ],
)
def test_rule_keeps_old_route_outside(change):
    assert not _rule(**change)


def _skip_unless_sm10x():
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    if tuple(get_compute_capability(torch.device("cuda"))) not in ((10, 0), (10, 3)):
        pytest.skip("rule covers SM100 / SM103 only")


H_QO, H_KV, D, P = 32, 8, 128, 64


def _metadata(lens, max_pages, num_pages, seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    perm = torch.randperm(num_pages, device=device, generator=g).to(torch.int32)
    pages = [(n + P - 1) // P for n in lens]
    table = torch.zeros(len(lens), max_pages, dtype=torch.int32, device=device)
    o = 0
    for i, n in enumerate(pages):
        table[i, :n] = perm[o : o + n]
        o += n
    indptr = torch.tensor(
        [0] + torch.tensor(pages).cumsum(0).tolist(), dtype=torch.int32, device=device
    )
    indices = torch.cat([table[i, :n] for i, n in enumerate(pages)])
    last = torch.tensor(
        [(n - 1) % P + 1 for n in lens], dtype=torch.int32, device=device
    )
    return table, indptr, indices, last


def _reference(q, k_cache, v_cache, table, lens, q_len):
    out = torch.empty(q.shape, dtype=torch.float32, device=q.device)
    group = H_QO // H_KV
    for i, n in enumerate(lens):
        pg = table[i, : (n + P - 1) // P].long()
        k = k_cache[pg].reshape(-1, H_KV, D)[:n].float().repeat_interleave(group, 1)
        v = v_cache[pg].reshape(-1, H_KV, D)[:n].float().repeat_interleave(group, 1)
        qi = q[i * q_len : (i + 1) * q_len].float()
        s = torch.einsum("qhd,khd->hqk", qi, k) / math.sqrt(D)
        pos = n - q_len + torch.arange(q_len, device=q.device)
        allowed = torch.arange(n, device=q.device)[None, :] <= pos[:, None]
        s = s.masked_fill(~allowed[None], float("-inf"))
        out[i * q_len : (i + 1) * q_len] = torch.einsum(
            "hqk,khd->qhd", s.softmax(-1), v
        )
    return out


@pytest.mark.parametrize("q_len", [1, 2, 4])
def test_cuda_graph_replay_follows_caller_block_table(q_len):
    """Capture once with a caller-owned block table, then grow / shrink the
    caches, rewrite the table in place, re-plan (plan or fast_decode_plan) and
    replay: every replay matches a reference."""
    _skip_unless_sm10x()
    dev = torch.device("cuda")
    torch.manual_seed(0)
    batch, max_pages = 4, 200
    num_pages = batch * max_pages
    k_cache = torch.randn(num_pages, P, H_KV, D, device=dev, dtype=BF16)
    v_cache = torch.randn_like(k_cache)
    block_tables = torch.zeros(batch, max_pages, dtype=torch.int32, device=dev)
    workspace = torch.zeros(256 << 20, dtype=torch.uint8, device=dev)
    q = torch.randn(batch * q_len, H_QO, D, device=dev, dtype=BF16)
    out = torch.empty_like(q)

    lens = [1000, 4000, 7000, 3000]
    table, indptr, indices, last = _metadata(lens, max_pages, num_pages, 0, dev)
    block_tables.copy_(table)
    w = BatchDecodeWithPagedKVCacheWrapper(
        workspace,
        "NHD",
        use_cuda_graph=True,
        use_tensor_cores=True,
        backend="auto",
        paged_kv_indptr_buffer=torch.zeros(batch + 1, dtype=torch.int32, device=dev),
        paged_kv_indices_buffer=torch.zeros(
            batch * max_pages, dtype=torch.int32, device=dev
        ),
        paged_kv_last_page_len_buffer=torch.zeros(batch, dtype=torch.int32, device=dev),
    )
    kw = dict(
        q_data_type=BF16,
        kv_data_type=BF16,
        o_data_type=BF16,
        sm_scale=1 / math.sqrt(D),
        q_len_per_req=q_len,
        block_tables=block_tables,
    )
    w.plan(indptr, indices, last, H_QO, H_KV, D, P, **kw)
    assert w.resolved_backend == "trtllm-gen"

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        w.run(q, (k_cache, v_cache), out=out)
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        w.run(q, (k_cache, v_cache), out=out)

    steps = [
        ([1001, 4001, 7001, 3001], "plan"),
        ([2500, 9000, 12000, 64], "plan"),
        ([2600, 9100, 12100, 65], "fast_decode_plan"),
        ([500, 700, 900, 1100], "fast_decode_plan"),
    ]
    for step, (lens, how) in enumerate(steps):
        table, indptr, indices, last = _metadata(
            lens, max_pages, num_pages, step + 1, dev
        )
        block_tables.copy_(table)
        if how == "plan":
            w.plan(indptr, indices, last, H_QO, H_KV, D, P, **kw)
        else:
            fast_decode_plan(
                w,
                indptr,
                indices,
                last,
                H_QO,
                H_KV,
                D,
                P,
                q_data_type=BF16,
                kv_data_type=BF16,
                sm_scale=1 / math.sqrt(D),
                q_len_per_req=q_len,
                global_override_indptr_cpu=indptr.cpu(),
            )
        assert w.resolved_backend == "trtllm-gen"
        out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        ref = _reference(q, k_cache, v_cache, table, lens, q_len)
        torch.testing.assert_close(out.float(), ref, atol=1e-2, rtol=1e-2)

    # Without the caller-owned table the same plan would resolve to another
    # path; a captured wrapper must refuse rather than switch.
    with pytest.raises(ValueError, match="frozen cudagraph shape"):
        w.plan(
            indptr,
            indices,
            last,
            H_QO,
            H_KV,
            D,
            P,
            q_data_type=BF16,
            kv_data_type=BF16,
            o_data_type=BF16,
            q_len_per_req=q_len,
        )


def test_env_override_keeps_old_route(monkeypatch):
    _skip_unless_sm10x()
    dev = torch.device("cuda")
    workspace = torch.zeros(128 << 20, dtype=torch.uint8, device=dev)
    batch, pages = 4, 4
    args = (
        torch.arange(batch + 1, dtype=torch.int32, device=dev) * pages,
        torch.arange(batch * pages, dtype=torch.int32, device=dev),
        torch.full((batch,), P, dtype=torch.int32, device=dev),
        H_QO,
        H_KV,
        D,
        P,
    )
    w = BatchDecodeWithPagedKVCacheWrapper(
        workspace, "NHD", use_tensor_cores=True, backend="auto"
    )
    w.plan(*args, q_data_type=BF16, kv_data_type=BF16)
    assert w.resolved_backend == "trtllm-gen"
    monkeypatch.setenv("FLASHINFER_DECODE_AUTO_TRTLLM_GEN", "0")
    w = BatchDecodeWithPagedKVCacheWrapper(
        workspace, "NHD", use_tensor_cores=True, backend="auto"
    )
    w.plan(*args, q_data_type=BF16, kv_data_type=BF16)
    assert w.resolved_backend != "trtllm-gen"
