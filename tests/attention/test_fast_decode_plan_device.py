import pytest
import torch

import flashinfer
from flashinfer.utils import is_sm90a_supported


@pytest.mark.parametrize(
    "metadata_device",
    ["cpu", pytest.param("cuda:1", marks=pytest.mark.gpu_resources(count=2))],
)
def test_fast_decode_plan_rejects_metadata_off_wrapper_device(metadata_device):
    # fast_decode_plan adopts indptr/indices/last_page_len as the wrapper's
    # buffers without copying, so metadata on any other device used to reach
    # the kernel as-is and fault at the next synchronization (#6391).
    if metadata_device == "cuda:1" and torch.cuda.device_count() < 2:
        pytest.skip("needs a second CUDA device")
    page_size = 16
    kv_lens = [40, 90, 64, 200]
    pages = [(n + page_size - 1) // page_size for n in kv_lens]
    kv_indptr = torch.tensor([0] + pages, dtype=torch.int32).cumsum(
        0, dtype=torch.int32
    )
    kv_indices = torch.arange(int(kv_indptr[-1]), dtype=torch.int32)
    kv_last_page_len = torch.tensor(
        [(n - 1) % page_size + 1 for n in kv_lens], dtype=torch.int32
    )
    workspace_buffer = torch.empty(32 * 1024 * 1024, dtype=torch.int8, device="cuda:0")
    wrapper = flashinfer.decode.BatchDecodeWithPagedKVCacheWrapper(
        workspace_buffer, "NHD", backend="fa2"
    )
    with pytest.raises(ValueError, match="must be on the wrapper's device"):
        flashinfer.fast_decode_plan(
            wrapper,
            kv_indptr.to(metadata_device),
            kv_indices.to(metadata_device),
            kv_last_page_len.to(metadata_device),
            8,
            2,
            128,
            page_size,
            q_data_type=torch.float16,
        )


@pytest.mark.parametrize("backend", ["fa2", "fa3"])
def test_fast_decode_plan_native_partial_pages(backend):
    device = torch.device("cuda:0")
    if backend == "fa3" and not is_sm90a_supported(device):
        pytest.skip("FA3 requires SM90a")

    page_size, num_q_heads, num_kv_heads, head_dim = 16, 32, 8, 128
    host_indptr = torch.tensor([0, 2, 3, 5], dtype=torch.int32)
    indptr = host_indptr.to(device)
    indices = torch.tensor([4, 1, 0, 3, 2], device=device, dtype=torch.int32)
    last = torch.tensor([1, 11, 15], device=device, dtype=torch.int32)
    q = torch.randn(3, num_q_heads, head_dim, dtype=torch.float16, device=device)
    kv = torch.randn(
        5, 2, page_size, num_kv_heads, head_dim, dtype=q.dtype, device=device
    )
    workspace = torch.empty(32 * 1024**2, dtype=torch.uint8, device=device)
    wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        workspace, "NHD", use_tensor_cores=True, backend=backend
    )
    shape = (num_q_heads, num_kv_heads, head_dim, page_size)
    # Initialize the module with full pages so a stale plan cannot satisfy
    # the comparison after the final-page lengths change.
    wrapper.plan(
        indptr, indices, torch.full_like(last, page_size), *shape, q_data_type=q.dtype
    )
    torch.cuda.current_stream(device).synchronize()
    flashinfer.fast_decode_plan(
        wrapper,
        indptr,
        indices,
        last,
        *shape,
        q_data_type=q.dtype,
        global_override_indptr_cpu=host_indptr,
    )
    actual, actual_lse = wrapper.run(q, kv, return_lse=True)
    torch.cuda.current_stream(device).synchronize()
    wrapper.plan(indptr, indices, last, *shape, q_data_type=q.dtype)
    expected, expected_lse = wrapper.run(q, kv, return_lse=True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual_lse, expected_lse, rtol=0, atol=0)
