"""
Copyright (c) 2024 by FlashInfer team.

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

import flashinfer
from flashinfer.utils import (
    determine_gemm_backend,
    get_compute_capability,
    has_flashinfer_jit_cache,
    is_sm90a_supported,
)
from flashinfer.jit.gemm import gen_gemm_module, gen_gemm_sm90_module


# H100 CI peak GPU memory: 63.8 GiB.
pytestmark = pytest.mark.gpu_exclusive

DTYPES = [torch.float16]
CUDA_DEVICES = ["cuda:0"]


@pytest.fixture(
    autouse=not has_flashinfer_jit_cache(),
    scope="module",
)
def warmup_jit():
    jit_specs = [gen_gemm_module()]
    if is_sm90a_supported(torch.device("cuda:0")):
        jit_specs.append(gen_gemm_sm90_module())
    flashinfer.jit.build_jit_specs(jit_specs, verbose=False)
    yield


@pytest.mark.parametrize("batch_size", [1, 77, 199])
@pytest.mark.parametrize("num_rows_per_batch", [3, 10, 99])
@pytest.mark.parametrize("d_in", [128, 1024, 4096])
@pytest.mark.parametrize("d_out", [128, 1024, 4096])
@pytest.mark.parametrize("use_weight_indices", [False, True])
@pytest.mark.parametrize("column_major", [False, True])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", CUDA_DEVICES)
@pytest.mark.parametrize("backend", ["sm90", "sm80"])
def test_segment_gemm(
    batch_size,
    num_rows_per_batch,
    d_in,
    d_out,
    use_weight_indices,
    column_major,
    dtype,
    device,
    backend,
):
    torch.manual_seed(42)
    if batch_size * num_rows_per_batch > 8192:
        pytest.skip("batch_size * num_rows_per_batch too large for test.")
    latest_supported_backend = determine_gemm_backend(torch.device(device))
    if backend == "sm90" and latest_supported_backend == "sm80":
        pytest.skip("sm90 backend not supported on this device.")
    torch.manual_seed(42)
    workspace_buffer = torch.empty(32 * 1024 * 1024, dtype=torch.int8, device=device)
    segment_gemm = flashinfer.gemm.SegmentGEMMWrapper(workspace_buffer, backend=backend)
    x = torch.randn(batch_size * num_rows_per_batch, d_in, dtype=dtype, device=device)
    if use_weight_indices:
        num_weights = 1024
        if column_major:
            weight = torch.randn(num_weights, d_out, d_in, dtype=dtype, device=device)
        else:
            weight = torch.randn(num_weights, d_in, d_out, dtype=dtype, device=device)
    else:
        if column_major:
            weight = torch.randn(batch_size, d_out, d_in, dtype=dtype, device=device)
        else:
            weight = torch.randn(batch_size, d_in, d_out, dtype=dtype, device=device)
    y = segment_gemm.run(
        x,
        weight,
        batch_size,
        weight_column_major=column_major,
        seg_lens=torch.full((batch_size,), num_rows_per_batch, dtype=torch.int64),
        weight_indices=(
            (torch.arange(0, batch_size, device=device) % num_weights)
            if use_weight_indices
            else None
        ),
    )

    if use_weight_indices:
        for i in range(batch_size):
            torch.testing.assert_close(
                y[i * num_rows_per_batch : (i + 1) * num_rows_per_batch],
                torch.matmul(
                    x[i * num_rows_per_batch : (i + 1) * num_rows_per_batch].float(),
                    (
                        weight[i % num_weights].float().T
                        if column_major
                        else weight[i % num_weights].float()
                    ),
                ).to(dtype),
                rtol=1e-3,
                atol=1e-3,
            )
    else:
        torch.testing.assert_close(
            y,
            torch.matmul(
                x.view(batch_size, num_rows_per_batch, d_in).float(),
                weight.float().transpose(-1, -2) if column_major else weight.float(),
            )
            .view(batch_size * num_rows_per_batch, d_out)
            .to(dtype),
            rtol=1e-3,
            atol=2e-3,
        )


def _sm80_wrapper(device):
    if get_compute_capability(device)[0] < 8:
        pytest.skip("SM80 grouped GEMM requires compute capability >= 8.0")
    workspace = torch.empty(32 << 20, dtype=torch.uint8, device=device)
    return flashinfer.gemm.SegmentGEMMWrapper(workspace, backend="sm80")


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("column_major", [False, True])
@pytest.mark.parametrize(
    "lengths,n",
    [
        ([0, 0], 128),
        ([1], 64),
        ([1, 1, 1, 1], 128),
        ([1, 1, 1, 129], 128),
        ([0, 127, 128, 129, 0, 255, 256, 257, 0], 136),
        ([1, 129] * 128, 512),
    ],
    ids=[
        "empty",
        "single_tile",
        "four_tiles",
        "five_tiles",
        "tile_edges",
        "multiple_waves",
    ],
)
def test_segment_gemm_sm80_scheduling(dtype, column_major, lengths, n):
    device = torch.device("cuda:0")
    with torch.cuda.stream(torch.cuda.Stream(device=device)):
        wrapper = _sm80_wrapper(device)
        groups = len(lengths)
        indices = ([2, 0, 2, 1] * ((groups + 3) // 4))[:groups]
        # Small integer operands keep FP32 partial sums exact for both layouts.
        x = torch.randint(-2, 3, (sum(lengths), 128), device=device).to(dtype)
        w = torch.randint(-2, 3, (3, 128, n), device=device).to(dtype)
        expected = torch.cat(
            [
                a.float() @ w[i].float()
                for a, i in zip(x.split(lengths), indices, strict=True)
            ]
        )
        weights = w.transpose(1, 2).contiguous() if column_major else w
        kwargs = dict(
            weight_column_major=column_major,
            seg_lens=torch.tensor(lengths, device=device),
            weight_indices=torch.tensor(indices, device=device),
        )
        result = wrapper.run(x, weights, groups, **kwargs)
        torch.testing.assert_close(result, expected.to(dtype), rtol=0, atol=0)
        # Preserve the SM80 epilogue's current beta=1 behavior across grid changes.
        out = torch.ones_like(result)
        result = wrapper.run(x, weights, groups, out=out, **kwargs)
        assert result is out
        torch.testing.assert_close(result, (expected + 1).to(dtype), rtol=0, atol=0)


def test_segment_gemm_sm80_graph_replay():
    device = torch.device("cuda:0")
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        wrapper = _sm80_wrapper(device)
        x = torch.ones((256, 128), device=device, dtype=torch.float16)
        w = torch.ones((3, 128, 128), device=device, dtype=x.dtype)
        w[1].mul_(2)
        ptr = torch.tensor([0, 0, 128, 256, 256], device=device)
        indices = torch.tensor([0, 1, 2, 0], device=device)
        out = torch.empty_like(x)

        def run():
            out.zero_()
            wrapper.run(x, w, 4, False, out=out, seg_indptr=ptr, weight_indices=indices)

        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            run()
        graph.replay()
        torch.testing.assert_close(out[:128], torch.full_like(out[:128], 256))
        torch.testing.assert_close(out[128:], torch.full_like(out[128:], 128))

        # The same shapes now describe five output tiles instead of two.
        ptr.copy_(torch.tensor([0, 1, 2, 127, 256], device=device))
        indices.copy_(torch.tensor([2, 0, 1, 2], device=device))
        x.mul_(2)
        w[2].mul_(3)
        for _ in range(2):
            graph.replay()
            for part, value in zip(
                out.split([1, 1, 125, 129]), [768, 256, 512, 768], strict=True
            ):
                torch.testing.assert_close(part, torch.full_like(part, value))


@pytest.mark.gpu_resources(count=2)
def test_segment_gemm_sm80_switch_devices():
    if torch.cuda.device_count() < 2:
        pytest.skip("Requires two CUDA devices")
    for ordinal in (0, 1, 0):
        device = torch.device("cuda", ordinal)
        with torch.cuda.device(device):
            wrapper = _sm80_wrapper(device)
            x = torch.ones((32, 128), device=device, dtype=torch.float16)
            w = torch.ones((32, 128, 128), device=device, dtype=x.dtype)
            y = wrapper.run(
                x,
                w,
                32,
                False,
                seg_lens=torch.ones(32, device=device, dtype=torch.int64),
            )
            torch.testing.assert_close(y, torch.full_like(x, 128))


if __name__ == "__main__":
    test_segment_gemm(199, 17, 128, 1024, False, False, torch.float16, "cuda:0", "auto")
    test_segment_gemm(199, 17, 128, 1024, False, True, torch.float16, "cuda:0", "auto")
    test_segment_gemm(199, 17, 128, 1024, True, False, torch.float16, "cuda:0", "auto")
    test_segment_gemm(199, 17, 128, 1024, True, True, torch.float16, "cuda:0", "auto")
