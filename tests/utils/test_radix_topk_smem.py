"""Regression tests for static shared memory in radix top-k launch budgeting."""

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

import os
import subprocess
import sys

import flashinfer
import pytest
import torch


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "op,deterministic", [("renorm", False), ("renorm", True), ("mask", False)]
)
@pytest.mark.parametrize("ctas", [1, 5])
@pytest.mark.parametrize("per_row_k", [False, True])
@pytest.mark.parametrize("cuda_graph", [False, True])
def test_radix_top_k_static_shared_memory(
    dtype, op, deterministic, ctas, per_row_k, cuda_graph
):
    device = torch.device("cuda:0")
    properties = torch.cuda.get_device_properties(device)
    if properties.multi_processor_count <= 16:
        pytest.skip("multi-CTA radix top-k requires more than 16 SMs")

    # Center a small sweep on the old dynamic budget. Unlike a single exact
    # boundary, this also catches nearby failures if the fixed layout changes.
    fixed_smem = 2080
    item_size = torch.empty((), dtype=dtype).element_size()
    chunk_size = (properties.shared_memory_per_block_optin - fixed_smem) // item_size
    for delta in range(-256, 257, 32):
        vocab_size = ctas * (chunk_size + delta) - 1
        _check_radix_boundary(
            dtype, op, deterministic, per_row_k, cuda_graph, device, vocab_size
        )


def _check_radix_boundary(
    dtype, op, deterministic, per_row_k, cuda_graph, device, vocab_size
):
    generator = torch.Generator(device=device).manual_seed(42)
    inputs = torch.rand((4, vocab_size), device=device, generator=generator)
    # Make the top ten values distinct even after casting to half precision.
    inputs[:, :10] = torch.arange(2, 12, device=device, dtype=torch.float32)
    if op == "renorm":
        inputs = inputs / inputs.sum(dim=-1, keepdim=True)
    inputs = inputs.to(dtype)
    k_values = torch.tensor([1, 3, 7, 10], device=device, dtype=torch.int32)
    k = k_values if per_row_k else 10

    reference_input = inputs.float()
    sorted_values = reference_input.topk(10, dim=-1).values
    if per_row_k:
        pivot = sorted_values.gather(1, (k_values.long() - 1).unsqueeze(1))
    else:
        pivot = sorted_values[:, -1:]
    keep = reference_input >= pivot
    if op == "renorm":
        expected = torch.where(keep, reference_input, 0)
        expected = expected / expected.sum(dim=-1, keepdim=True)

        def run(inputs, k):
            return flashinfer.sampling.top_k_renorm_probs(
                inputs, k, is_deterministic=deterministic
            )
    else:
        expected = torch.where(keep, reference_input, float("-inf"))
        run = flashinfer.sampling.top_k_mask_logits

    atol, rtol = (1e-5, 1e-4) if dtype == torch.float32 else (2e-3, 1e-2)

    # Warm up outside capture so the JIT module and workspace are already ready.
    for _ in range(3):
        actual = run(inputs, k)
    torch.cuda.synchronize(device)
    if deterministic:
        torch.testing.assert_close(run(inputs, k), actual, atol=0, rtol=0)
    if cuda_graph:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = run(inputs, k)
        for _ in range(3):
            graph.replay()
            torch.cuda.synchronize(device)
            torch.testing.assert_close(actual.float(), expected, atol=atol, rtol=rtol)
    else:
        torch.testing.assert_close(actual.float(), expected, atol=atol, rtol=rtol)
    if op == "renorm":
        assert torch.equal(actual > 0, keep)
    else:
        assert torch.equal(torch.isfinite(actual), keep)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("op", ["basic", "page_table", "ragged"])
@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("cuda_graph", [False, True])
def test_radix_top_k_transform_shared_memory(
    monkeypatch, dtype, op, deterministic, cuda_graph
):
    monkeypatch.setenv("FLASHINFER_TOPK_ALGO", "multi_cta")
    device = torch.device("cuda:0")
    properties = torch.cuda.get_device_properties(device)
    if properties.multi_processor_count <= 16:
        pytest.skip("multi-CTA radix top-k requires more than 16 SMs")
    item_size = torch.empty((), dtype=dtype).element_size()
    capacity = (properties.shared_memory_per_block_optin - 2080) // item_size
    for delta in (-32, 0, 32):
        size = 5 * (capacity + delta) - 1
        scores = torch.rand((4, size), device=device, dtype=dtype)
        scores[:, :10] = torch.arange(2, 12, device=device, dtype=dtype)
        lengths = torch.full((4,), size, device=device, dtype=torch.int32)
        offsets = torch.arange(4, device=device, dtype=torch.int32) * size
        page_table = (
            torch.arange(size, device=device, dtype=torch.int32)
            .expand(4, -1)
            .contiguous()
        )

        def run():
            if op == "basic":
                return flashinfer.top_k(scores, 10, deterministic=deterministic)[1]
            if op == "page_table":
                return flashinfer.top_k_page_table_transform(
                    scores, page_table, lengths, 10, deterministic=deterministic
                )
            return flashinfer.top_k_ragged_transform(
                scores, offsets, lengths, 10, deterministic=deterministic
            )

        expected = torch.arange(
            10, device=device, dtype=torch.int64 if op == "basic" else torch.int32
        ).expand(4, -1)
        if op == "ragged":
            expected = expected + offsets[:, None]
        actual = run()
        torch.cuda.synchronize(device)
        if deterministic:
            torch.testing.assert_close(run(), actual, atol=0, rtol=0)
        if cuda_graph:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                actual = run()
            for _ in range(3):
                graph.replay()
                torch.cuda.synchronize(device)
                torch.testing.assert_close(
                    actual.sort(-1).values, expected, atol=0, rtol=0
                )
        else:
            torch.testing.assert_close(actual.sort(-1).values, expected, atol=0, rtol=0)


def _invoke_radix_op(op, x, deterministic):
    device = x.device
    vocab_size = x.shape[1]
    if op == "renorm":
        flashinfer.sampling.top_k_renorm_probs(x, 20, is_deterministic=deterministic)
    elif op == "mask":
        flashinfer.sampling.top_k_mask_logits(x, 20)
    elif op == "basic":
        flashinfer.top_k(x, 20, deterministic=deterministic)
    elif op == "page_table":
        lengths = torch.full((1,), vocab_size, device=device, dtype=torch.int32)
        page_table = torch.arange(
            vocab_size, device=device, dtype=torch.int32
        ).unsqueeze(0)
        flashinfer.top_k_page_table_transform(
            x, page_table, lengths, 20, deterministic=deterministic
        )
    else:
        lengths = torch.full((1,), vocab_size, device=device, dtype=torch.int32)
        offsets = torch.zeros((1,), device=device, dtype=torch.int32)
        flashinfer.top_k_ragged_transform(
            x, offsets, lengths, 20, deterministic=deterministic
        )


@pytest.mark.parametrize(
    "op,deterministic",
    [
        ("renorm", False),
        ("renorm", True),
        ("mask", False),
        ("basic", False),
        ("basic", True),
        ("page_table", False),
        ("ragged", False),
    ],
)
def test_radix_top_k_rejects_oversubscribed_multi_cta(monkeypatch, op, deterministic):
    """Multi-CTA radix kernels must return an error instead of deadlocking when
    a single row requires more CTAs than the GPU can keep resident concurrently."""
    if op in ("basic", "page_table", "ragged"):
        monkeypatch.setenv("FLASHINFER_TOPK_ALGO", "multi_cta")
    device = torch.device("cuda:0")
    properties = torch.cuda.get_device_properties(device)
    # Warm up the JIT module on a small single-CTA shape in the parent process
    # so the subprocess timeout only guards the oversubscribed launch itself.
    _invoke_radix_op(
        op, torch.ones((1, 64), device=device, dtype=torch.float32), deterministic
    )
    torch.cuda.synchronize(device)

    # Each CTA holds at most (optin_smem - fixed_smem) / 4 fp32 elements and uses
    # 1024 threads + near-max dynamic shared memory.
    max_elems_per_cta = (properties.shared_memory_per_block_optin - 2080) // 4
    max_ctas_per_sm = max(
        1,
        properties.shared_memory_per_multiprocessor
        // max(1, properties.shared_memory_per_block_optin - 4096),
    )
    vocab_size = (
        properties.multi_processor_count * max_ctas_per_sm + 2
    ) * max_elems_per_cta

    # Run the oversubscribed launch in an isolated subprocess with a timeout so
    # a regression fails this test instead of wedging the CUDA context / CI job.
    script = """
import sys, torch, flashinfer

op = sys.argv[1]
deterministic = sys.argv[2] == "True"
vocab_size = int(sys.argv[3])
device = torch.device("cuda:0")
x = torch.ones((1, vocab_size), device=device, dtype=torch.float32)
try:
    if op == "renorm":
        flashinfer.sampling.top_k_renorm_probs(x, 20, is_deterministic=deterministic)
    elif op == "mask":
        flashinfer.sampling.top_k_mask_logits(x, 20)
    elif op == "basic":
        flashinfer.top_k(x, 20, deterministic=deterministic)
    elif op == "page_table":
        lengths = torch.full((1,), vocab_size, device=device, dtype=torch.int32)
        page_table = torch.arange(vocab_size, device=device, dtype=torch.int32).unsqueeze(0)
        flashinfer.top_k_page_table_transform(
            x, page_table, lengths, 20, deterministic=deterministic
        )
    else:
        lengths = torch.full((1,), vocab_size, device=device, dtype=torch.int32)
        offsets = torch.zeros((1,), device=device, dtype=torch.int32)
        flashinfer.top_k_ragged_transform(
            x, offsets, lengths, 20, deterministic=deterministic
        )
    torch.cuda.synchronize(device)
except RuntimeError as exc:
    msg = str(exc)
    assert "multi-CTA" in msg and "software barrier" in msg, f"unexpected error: {msg}"
    if op in ("renorm", "mask", "basic"):
        assert "filter_apply_order" in msg, f"missing fallback hint: {msg}"
    sys.exit(0)
raise SystemExit("expected RuntimeError for oversubscribed multi-CTA launch")
"""
    env = os.environ.copy()
    if op in ("basic", "page_table", "ragged"):
        env["FLASHINFER_TOPK_ALGO"] = "multi_cta"
    proc = subprocess.run(
        [sys.executable, "-c", script, op, str(deterministic), str(vocab_size)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, (
        f"oversubscribed multi-CTA check failed for op={op}, "
        f"deterministic={deterministic}:\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
