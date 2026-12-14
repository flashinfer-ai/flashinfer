"""
Copyright (c) 2023 by FlashInfer team.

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

import pytest
import torch
from tests.jit.test_helpers.jit_utils import (
    gen_decode_attention_modules,
    gen_prefill_attention_modules,
)

import flashinfer
from flashinfer.jit.attention import gen_pod_module
from flashinfer.utils import has_flashinfer_jit_cache
from tests.infra.test_helpers.parametrize import (
    pairwise_product_cases,
    parametrize_product,
)


@pytest.fixture(
    autouse=not has_flashinfer_jit_cache(),
    scope="module",
)
def warmup_jit():
    flashinfer.jit.build_jit_specs(
        gen_decode_attention_modules(
            [torch.float16],  # q_dtypes
            [torch.float16],  # kv_dtypes
            [128],  # head_dims
            [0],  # pos_encoding_modes
            [False],  # use_sliding_windows
            [False],  # use_fp16_qk_reductions
        )
        + gen_prefill_attention_modules(
            [torch.float16],  # q_dtypes
            [
                torch.float16,
            ],  # kv_dtypes
            [128],  # head_dims
            [0],  # pos_encoding_modes
            [False],  # use_sliding_windows
            [False],  # use_logits_soft_cap
            [False],  # use_fp16_qk_reductions
        )
        + [
            gen_pod_module(
                torch.float16,  # dtype_q
                torch.float16,  # dtype_kv
                torch.float16,  # dtype_o
                128,  # head_dim
                0,  # pos_encoding_mode_p
                False,  # use_sliding_window_p
                False,  # use_logits_soft_cap_p
                False,  # use_fp16_qk_reduction
                torch.int32,  # dtype_idx
                0,  # pos_encoding_mode_d
                False,  # use_sliding_window_d
                False,  # use_logits_soft_cap_d
            )
        ],
        verbose=False,
    )
    yield


@parametrize_product(
    {
        "kv_len_p": [127, 12288],
        "qo_len_p": [127, 12288],
        "causal": [False, True],
        "batch_size_d": [1, 17, 127],
        "kv_len_d": [127, 12288],
        "page_size_d": [1, 16],
        "kv_layout_d": ["NHD"],
        "num_kv_heads": [8],
        "num_qo_heads": [8, 32],
        "head_dim": [128],
        "pos_encoding_mode": ["NONE"],
        "q_dtype": [torch.float16],
        "kv_dtype": [torch.float16],
        "contiguous_kv": [True],
    },
    regular=pairwise_product_cases,
)
def test_pod_with_paged_kv_cache(
    # Prefill params
    kv_len_p,
    qo_len_p,
    causal,
    # Decode params
    batch_size_d,
    kv_len_d,
    page_size_d,
    kv_layout_d,
    # Shared params
    num_kv_heads,
    num_qo_heads,
    head_dim,
    pos_encoding_mode,
    q_dtype,
    kv_dtype,
    contiguous_kv,
):
    if causal and qo_len_p > kv_len_p:
        pytest.skip("Causal prefill with qo_len_p > kv_len_p is not supported")
    # Prefill inputs
    q_p = torch.randn(
        qo_len_p, num_qo_heads, head_dim, device="cuda:0", dtype=torch.float16
    )
    k_p = torch.randn(
        kv_len_p, num_kv_heads, head_dim, device="cuda:0", dtype=torch.float16
    )
    v_p = torch.randn(
        kv_len_p, num_kv_heads, head_dim, device="cuda:0", dtype=torch.float16
    )
    # Generate prefill reference output
    o_ref_p = flashinfer.prefill.single_prefill_with_kv_cache(
        q_p,
        k_p,
        v_p,
        causal=causal,
        pos_encoding_mode=pos_encoding_mode,
    )
    # Decode inputs
    q_d = torch.randn(
        batch_size_d, num_qo_heads, head_dim, device="cuda:0", dtype=torch.float16
    )
    num_pages_per_seq = (kv_len_d + page_size_d - 1) // page_size_d
    total_num_pages = num_pages_per_seq * batch_size_d
    if kv_layout_d == "HND":
        kv_shape = [total_num_pages, 2, num_kv_heads, page_size_d, head_dim]
    else:
        kv_shape = [total_num_pages, 2, page_size_d, num_kv_heads, head_dim]
    if not contiguous_kv:
        tmp = [kv_shape[0]]
        for v_d in kv_shape[1:]:
            tmp.append(2)
            tmp.append(v_d)
        kv_shape = tmp
        kv_data_fp32 = torch.randn(*kv_shape, device="cuda:0", dtype=torch.float32)
        kv_data = kv_data_fp32.to(kv_dtype)
        kv_data = kv_data[:, 1, :, 1, :, 1, :, 1, :]
        kv_data_fp32 = kv_data_fp32[:, 1, :, 1, :, 1, :, 1, :]
        # actual data is stored in non-contiguous memory
        assert (
            kv_data.stride(-4)
            != kv_data.shape[-3] * kv_data.shape[-2] * kv_data.shape[-1]
        )
    else:
        kv_data_fp32 = torch.randn(*kv_shape, device="cuda:0", dtype=torch.float32)
        kv_data = kv_data_fp32.to(kv_dtype)
    kv_indptr_d = (
        torch.arange(0, batch_size_d + 1, device="cuda:0", dtype=torch.int32)
        * num_pages_per_seq
    )
    kv_indices_d = torch.arange(0, total_num_pages, device="cuda:0", dtype=torch.int32)
    kv_last_page_len = torch.full(
        (batch_size_d,),
        (kv_len_d - 1) % page_size_d + 1,
        device="cuda:0",
        dtype=torch.int32,
    )

    # Generate decode reference output
    decode_workspace_buffer = torch.empty(
        32 * 1024 * 1024, device="cuda:0", dtype=torch.int8
    )
    decode_wrapper = flashinfer.decode.BatchDecodeWithPagedKVCacheWrapper(
        decode_workspace_buffer, kv_layout_d
    )
    decode_wrapper.plan(
        kv_indptr_d,
        kv_indices_d,
        kv_last_page_len,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        page_size_d,
        pos_encoding_mode=pos_encoding_mode,
        data_type=kv_dtype,
        q_data_type=q_dtype,
    )
    o_ref_d = decode_wrapper.run(q_d, kv_data)

    workspace_buffer = torch.empty(32 * 1024 * 1024, device="cuda:0", dtype=torch.int8)
    pod_wrapper = flashinfer.PODWithPagedKVCacheWrapper(
        workspace_buffer,
        kv_layout_d,
    )
    pod_wrapper.plan(
        kv_indptr_d,
        kv_indices_d,
        kv_last_page_len,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        page_size_d,
        pos_encoding_mode=pos_encoding_mode,
        data_type=kv_dtype,
        q_data_type=q_dtype,
    )

    o_p, o_d = pod_wrapper.run(
        q_p,
        k_p,
        v_p,
        q_d,
        kv_data,
        pos_encoding_mode_p=pos_encoding_mode,
        causal_p=causal,
    )
    # Prefill is run with batch size 1
    torch.testing.assert_close(
        o_p, o_ref_p, rtol=1e-3, atol=1e-3, msg="Prefill mismatch"
    )
    # Decode uses all batches at once.
    torch.testing.assert_close(
        o_d, o_ref_d, rtol=1e-3, atol=1e-3, msg="Decode mismatch"
    )


class _PODCase:
    """A POD problem with a split-KV prefill, and its reference outputs."""

    def __init__(self, seed, kv_len_p=4096, use_cuda_graph=False):
        torch.manual_seed(seed)
        num_heads, head_dim, page_size = 8, 128, 16
        qo_len_p = 128
        batch_size_d, kv_len_d = 8, 1024
        device = "cuda:0"

        def rand(*shape):
            return torch.randn(*shape, device=device, dtype=torch.float16)

        self.q_p = rand(qo_len_p, num_heads, head_dim)
        self.k_p = rand(kv_len_p, num_heads, head_dim)
        self.v_p = rand(kv_len_p, num_heads, head_dim)
        self.q_d = rand(batch_size_d, num_heads, head_dim)

        num_pages_per_seq = kv_len_d // page_size
        total_num_pages = num_pages_per_seq * batch_size_d
        self.kv_data = rand(total_num_pages, 2, page_size, num_heads, head_dim)
        indptr = (
            torch.arange(0, batch_size_d + 1, device=device, dtype=torch.int32)
            * num_pages_per_seq
        )
        indices = torch.arange(0, total_num_pages, device=device, dtype=torch.int32)
        last_page_len = torch.full(
            (batch_size_d,), page_size, device=device, dtype=torch.int32
        )
        plan_args = (
            indptr,
            indices,
            last_page_len,
            num_heads,
            num_heads,
            head_dim,
            page_size,
        )

        graph_buffers = {}
        if use_cuda_graph:
            graph_buffers = dict(
                use_cuda_graph=True,
                paged_kv_indptr_buffer=torch.empty_like(indptr),
                paged_kv_indices_buffer=torch.empty_like(indices),
                paged_kv_last_page_len_buffer=torch.empty_like(last_page_len),
            )
        self.wrapper = flashinfer.PODWithPagedKVCacheWrapper(
            torch.empty(32 * 1024 * 1024, device=device, dtype=torch.int8),
            "NHD",
            **graph_buffers,
        )
        self.wrapper.plan(*plan_args, data_type=torch.float16)

        self.decode_wrapper = flashinfer.decode.BatchDecodeWithPagedKVCacheWrapper(
            torch.empty(32 * 1024 * 1024, device=device, dtype=torch.int8), "NHD"
        )
        self.decode_wrapper.plan(*plan_args, data_type=torch.float16)

    def new_queries(self):
        self.q_p.copy_(torch.randn_like(self.q_p))
        self.q_d.copy_(torch.randn_like(self.q_d))

    def reference(self):
        return (
            flashinfer.prefill.single_prefill_with_kv_cache(
                self.q_p, self.k_p, self.v_p, causal=False
            ),
            self.decode_wrapper.run(self.q_d, self.kv_data),
        )

    def run(self):
        return self.wrapper.run(self.q_p, self.k_p, self.v_p, self.q_d, self.kv_data)


def _assert_pod_close(outputs, reference, tol=1e-3):
    for out, ref, name in zip(outputs, reference, ("Prefill", "Decode"), strict=True):
        torch.testing.assert_close(out, ref, rtol=tol, atol=tol, msg=f"{name} mismatch")


def test_pod_cuda_graph_replay():
    case = _PODCase(seed=0, use_cuda_graph=True)
    case.run()  # compile and allocate outside of the capture

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = case.run()

    for _ in range(3):
        case.new_queries()
        reference = case.reference()
        graph.replay()
        _assert_pod_close(outputs, reference)


def test_pod_non_default_stream():
    case = _PODCase(seed=0)
    case.run()
    case.new_queries()
    reference = case.reference()
    torch.cuda.synchronize()

    stream = torch.cuda.Stream()
    torch.cuda._sleep(2_000_000_000)  # keep the default stream busy
    with torch.cuda.stream(stream):
        outputs = case.run()
    stream.synchronize()
    _assert_pod_close(outputs, reference)
    torch.cuda.synchronize()


def test_pod_concurrent_streams():
    # The prefill has to be long enough for the two launches to run at the same
    # time on the GPU; with a 4096-token prefill this test passes without the fix.
    cases = [_PODCase(seed=seed, kv_len_p=32768) for seed in range(2)]
    # Each case run on its own is its reference.
    references = [case.run() for case in cases]
    streams = [torch.cuda.Stream() for _ in cases]
    torch.cuda.synchronize()

    outputs = []
    for _ in range(50):
        for case, reference, stream in zip(cases, references, streams, strict=True):
            with torch.cuda.stream(stream):
                outputs.append((case.run(), reference))
    for stream in streams:
        stream.synchronize()
    for out, reference in outputs:
        _assert_pod_close(out, reference, tol=1e-2)


if __name__ == "__main__":
    test_pod_with_paged_kv_cache(
        # Prefill params
        128,
        128,
        True,
        # Decode params
        80,
        12288,
        16,
        "NHD",
        # Other shared params
        8,
        8,
        128,
        "NONE",
        torch.float16,
        torch.float16,
        True,
    )
    test_pod_with_paged_kv_cache(
        # Prefill params
        12288,
        12288,
        True,
        # Decode params
        220,
        12288,
        16,
        "NHD",
        # Other shared params
        4,
        16,
        128,
        "NONE",
        torch.float16,
        torch.float16,
        True,
    )
    test_pod_with_paged_kv_cache(
        # Prefill params
        16384,
        16384,
        True,
        # Decode params
        250,
        12288,
        16,
        "NHD",
        # Other shared params
        4,
        16,
        128,
        "NONE",
        torch.float16,
        torch.float16,
        True,
    )
    print("POD test(s) passed!")
