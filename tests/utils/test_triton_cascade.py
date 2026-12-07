import pytest
import torch

import flashinfer
import flashinfer.triton
from tests.attention.test_helpers.test_helpers import skip_on_gpu_arch_error


@skip_on_gpu_arch_error
@pytest.mark.parametrize("seq_len", [2048])
@pytest.mark.parametrize("num_heads", [32])
@pytest.mark.parametrize("head_dim", [128])
def test_merge_state(seq_len, num_heads, head_dim):
    va = torch.randn(seq_len, num_heads, head_dim).half().to("cuda:0")
    sa = torch.randn(seq_len, num_heads, dtype=torch.float32).to("cuda:0")
    vb = torch.randn(seq_len, num_heads, head_dim).half().to("cuda:0")
    sb = torch.randn(seq_len, num_heads, dtype=torch.float32).to("cuda:0")
    v_merged, s_merged = flashinfer.triton.cascade.merge_state(va, sa, vb, sb)
    v_merged_std, s_merged_std = flashinfer.merge_state(va, sa, vb, sb)

    assert torch.allclose(v_merged, v_merged_std, atol=1e-2)
    assert torch.allclose(s_merged, s_merged_std, atol=1e-2)


@skip_on_gpu_arch_error
@pytest.mark.parametrize("seq_len", [2048])
@pytest.mark.parametrize("num_heads", [32])
@pytest.mark.parametrize("head_dim", [128])
def test_merge_state_in_place(seq_len, num_heads, head_dim):
    v = torch.randn(seq_len, num_heads, head_dim).half()
    v_std = v.clone()
    v, v_std = v.to("cuda:0"), v_std.to("cuda:0")
    s = torch.randn(seq_len, num_heads, dtype=torch.float32)
    s_std = s.clone()
    s, s_std = s.to("cuda:0"), s_std.to("cuda:0")
    v_other = torch.randn(seq_len, num_heads, head_dim).half().to("cuda:0")
    s_other = torch.randn(seq_len, num_heads, dtype=torch.float32).to("cuda:0")
    flashinfer.merge_state_in_place(v_std, s_std, v_other, s_other)
    flashinfer.triton.cascade.merge_state_in_place(v, s, v_other, s_other)

    assert torch.allclose(v, v_std, atol=1e-2)
    assert torch.allclose(s, s_std, atol=1e-2)


@skip_on_gpu_arch_error
@pytest.mark.parametrize("seq_len", [2048])
@pytest.mark.parametrize("num_heads", [32])
@pytest.mark.parametrize("head_dim", [128])
@pytest.mark.parametrize("num_states", [100])
def test_merge_states(seq_len, num_states, num_heads, head_dim):
    v = torch.randn(seq_len, num_states, num_heads, head_dim).half().to("cuda:0")
    s = torch.randn(seq_len, num_states, num_heads, dtype=torch.float32).to("cuda:0")
    v_merged_std, s_merged_std = flashinfer.merge_states(v, s)
    v_merged, s_merged = flashinfer.triton.cascade.merge_states(v, s)

    assert torch.allclose(v_merged, v_merged_std, atol=1e-2)
    assert torch.allclose(s_merged, s_merged_std, atol=1e-2)


@skip_on_gpu_arch_error
@pytest.mark.parametrize("seq_len", [2048])
@pytest.mark.parametrize("num_heads", [32])
@pytest.mark.parametrize("head_dim", [128])
def test_variable_length_merge_states(seq_len, num_heads, head_dim):
    max_index_sets = 512
    lengths = torch.randint(low=1, high=max_index_sets, size=(seq_len,))
    indptr = [0]
    for i in range(seq_len):
        indptr.append(indptr[-1] + lengths[i])
    v = torch.randn(indptr[-1], num_heads, head_dim).half().to("cuda:0")
    s = torch.randn(indptr[-1], num_heads, dtype=torch.float32).to("cuda:0")
    indptr = torch.tensor(indptr, dtype=torch.int32).to("cuda:0")
    v_merged, s_merged = flashinfer.triton.cascade.variable_length_merge_states(
        v, s, indptr
    )
    for i in range(seq_len):
        sub_v = v[indptr[i] : indptr[i + 1]]
        sub_s = s[indptr[i] : indptr[i + 1]]
        sub_v = torch.unsqueeze(sub_v, 0)
        sub_s = torch.unsqueeze(sub_s, 0)
        v_merged_std, s_merged_std = flashinfer.merge_states(sub_v, sub_s)
        v_merged_std = torch.squeeze(v_merged_std, 0)
        s_merged_std = torch.squeeze(s_merged_std, 0)
        assert v_merged[i].shape == v_merged_std.shape
        assert torch.allclose(v_merged[i], v_merged_std, atol=1e-2)
        assert torch.allclose(s_merged[i], s_merged_std, atol=1e-2)


def test_merge_states_kernel_large_offset():
    """Regression test for #10811: int32 offset overflow in merge_states_kernel.

    With seq_len=524289, num_index_sets=2, num_heads=16, head_dim=128 the
    last program's element offset reaches 2**31, which wrapped negative in
    int32 and faulted with an illegal memory access.
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    seq_len, num_index_sets, num_heads, head_dim = 524289, 2, 16, 128
    needed = seq_len * num_heads * head_dim * 2 * (num_index_sets + 1)
    if torch.cuda.mem_get_info()[0] < needed:
        pytest.skip("Not enough free GPU memory for the large-offset case")
    from flashinfer.triton.kernels.cascade import merge_states_kernel

    v = torch.ones(
        (seq_len, num_index_sets, num_heads, head_dim),
        device="cuda",
        dtype=torch.float16,
    )
    s = torch.zeros(
        (seq_len, num_index_sets, num_heads), device="cuda", dtype=torch.float32
    )
    v_merged = torch.empty(
        (seq_len, num_heads, head_dim), device="cuda", dtype=torch.float16
    )
    s_merged = torch.empty((seq_len, num_heads), device="cuda", dtype=torch.float32)
    merge_states_kernel[(seq_len,)](
        v, s, v_merged, s_merged, num_index_sets, num_heads, head_dim, bdx=128, bdy=16
    )
    torch.cuda.synchronize()
    # Equal states merge to the same value; check the rows past the 2**31 offset.
    assert torch.all(v_merged[-1] == 1.0)
    assert torch.allclose(
        s_merged[-1],
        torch.ones_like(s_merged[-1]),  # log2-domain lse of two equal states
    )


def test_triton_cascade_kernels_low_lse_and_empty_states():
    """Verify Triton cascade kernels handle low LSEs (<= -5e4) and -inf/empty states."""
    from flashinfer.triton.kernels.cascade import (
        merge_state_in_place_kernel,
        merge_state_kernel,
        merge_states_kernel,
        variable_length_merge_states_kernel,
    )

    device = "cuda:0"
    torch.manual_seed(0)

    # Single state at s = -50000 must preserve v and s exactly (regression for #10486).
    v = torch.full((1, 1, 1, 1), 11.0 / 12.0, device=device, dtype=torch.float32)
    s = torch.full((1, 1, 1), -50000.0, device=device, dtype=torch.float32)
    v_out = torch.empty((1, 1, 1), device=device, dtype=torch.float32)
    s_out = torch.empty((1, 1), device=device, dtype=torch.float32)
    merge_states_kernel[(1,)](v, s, v_out, s_out, 1, 1, 1, bdx=1, bdy=1)
    torch.testing.assert_close(v_out, v.squeeze(1), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(s_out, s.squeeze(1), atol=1e-6, rtol=1e-6)

    # Multi-state merge with LSEs well below -5e4 and mixed/all -inf states.
    v_inf = torch.randn((2, 3, 2, 8), device=device, dtype=torch.float32)
    s_inf = torch.full((2, 3, 2), float("-inf"), device=device, dtype=torch.float32)
    s_inf[1, 1, :] = -60000.0
    v_inf_out = torch.empty((2, 2, 8), device=device, dtype=torch.float32)
    s_inf_out = torch.empty((2, 2), device=device, dtype=torch.float32)
    merge_states_kernel[(2,)](v_inf, s_inf, v_inf_out, s_inf_out, 3, 2, 8, bdx=8, bdy=2)
    assert torch.equal(v_inf_out[0], torch.zeros_like(v_inf_out[0]))
    assert torch.isneginf(s_inf_out[0]).all()
    torch.testing.assert_close(v_inf_out[1], v_inf[1, 1], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(s_inf_out[1], s_inf[1, 1], atol=1e-5, rtol=1e-5)

    # variable_length_merge_states with s = -60000, empty segment, and -inf segment.
    v_var = torch.randn((4, 2, 8), device=device, dtype=torch.float32)
    s_var = torch.tensor(
        [
            [-60000.0, -60000.0],
            [-60000.0, -60000.0],
            [-60000.0, -60000.0],
            [float("-inf"), float("-inf")],
        ],
        device=device,
        dtype=torch.float32,
    )
    indptr = torch.tensor([0, 1, 3, 3, 4], device=device, dtype=torch.int32)
    v_var_out = torch.empty((4, 2, 8), device=device, dtype=torch.float32)
    s_var_out = torch.empty((4, 2), device=device, dtype=torch.float32)
    variable_length_merge_states_kernel[(4,)](
        v_var, s_var, indptr, v_var_out, s_var_out, 2, 8, bdx=8, bdy=2
    )
    torch.testing.assert_close(v_var_out[0], v_var[0], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        s_var_out[0], torch.full((2,), -60000.0, device=device), atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        v_var_out[1], 0.5 * (v_var[1] + v_var[2]), atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        s_var_out[1], torch.full((2,), -59999.0, device=device), atol=1e-5, rtol=1e-5
    )
    assert torch.equal(v_var_out[2], torch.zeros_like(v_var_out[2]))
    assert torch.isneginf(s_var_out[2]).all()
    assert torch.equal(v_var_out[3], torch.zeros_like(v_var_out[3]))
    assert torch.isneginf(s_var_out[3]).all()

    # merge_state and merge_state_in_place with (-inf, -inf) and (-inf, -60000).
    va = torch.full((2, 2, 8), 3.0, device=device, dtype=torch.float32)
    vb = torch.full((2, 2, 8), 5.0, device=device, dtype=torch.float32)
    sa = torch.tensor(
        [[float("-inf"), float("-inf")], [float("-inf"), -60000.0]],
        device=device,
        dtype=torch.float32,
    )
    sb = torch.tensor(
        [[float("-inf"), -60000.0], [-60000.0, -60000.0]],
        device=device,
        dtype=torch.float32,
    )
    vm = torch.empty_like(va)
    sm = torch.empty_like(sa)
    merge_state_kernel[(2,)](va, sa, vb, sb, vm, sm, 2, 8, bdx=8, bdy=2)
    assert torch.equal(vm[0, 0], torch.zeros(8, device=device))
    assert torch.isneginf(sm[0, 0])
    torch.testing.assert_close(vm[0, 1], vb[0, 1], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        sm[0, 1], torch.tensor(-60000.0, device=device), atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(vm[1, 1], torch.full((8,), 4.0, device=device))
    torch.testing.assert_close(
        sm[1, 1], torch.tensor(-59999.0, device=device), atol=1e-5, rtol=1e-5
    )

    va_ip = va.clone()
    sa_ip = sa.clone()
    merge_state_in_place_kernel[(2,)](va_ip, sa_ip, vb, sb, 2, 8, None, bdx=8, bdy=2)
    torch.testing.assert_close(va_ip, vm, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(sa_ip, sm, atol=1e-5, rtol=1e-5)


@skip_on_gpu_arch_error
def test_merge_states_low_lse_matches_cuda():
    """Verify Triton merge_states and variable_length_merge_states match CUDA for LSE <= -5e4."""
    device = "cuda:0"
    torch.manual_seed(0)

    v = torch.randn((16, 4, 8, 64), device=device, dtype=torch.float16)
    s = torch.randn((16, 4, 8), device=device, dtype=torch.float32) - 60000.0
    v_triton, s_triton = flashinfer.triton.cascade.merge_states(v, s)
    v_std, s_std = flashinfer.merge_states(v, s)
    assert torch.allclose(v_triton, v_std, atol=1e-2)
    assert torch.allclose(s_triton, s_std, atol=1e-2)

    v_var = torch.randn((3, 4, 64), device=device, dtype=torch.float32)
    s_var = torch.full((3, 4), -60000.0, device=device, dtype=torch.float32)
    indptr = torch.tensor([0, 1, 3], device=device, dtype=torch.int32)
    v_var_out, s_var_out = flashinfer.triton.cascade.variable_length_merge_states(
        v_var, s_var, indptr
    )
    torch.testing.assert_close(v_var_out[0], v_var[0], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        s_var_out[0], torch.full((4,), -60000.0, device=device), atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        v_var_out[1], 0.5 * (v_var[1] + v_var[2]), atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        s_var_out[1], torch.full((4,), -59999.0, device=device), atol=1e-5, rtol=1e-5
    )
