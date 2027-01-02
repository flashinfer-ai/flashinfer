# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for Blackwell 256-bit L1-bypass state I/O in CuTe-DSL KDA prefill."""

import pytest
import torch

import flashinfer.kda as fi_kda
import flashinfer.kda_prefill_cute as fi_cute
from flashinfer.kda_prefill import RecurrentKDAPrefillWorkspace


def _require_sm10x_cute_dsl():
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    cc = torch.cuda.get_device_capability()
    if cc not in ((10, 0), (10, 3), (10, 7)):
        pytest.skip(f"SM100-family GPU required, got {cc}")
    if not fi_cute._is_cute_dsl_kda_runtime_available():
        pytest.skip("CuTe-DSL KDA runtime unavailable")


def _make_16b_only_view(
    shape: tuple[int, ...], dtype: torch.dtype, device: str | torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a backing buffer and a contiguous view that is 16B-aligned, NOT 32B-aligned."""
    elem_bytes = torch.empty((), dtype=dtype).element_size()
    shift_elems = 16 // elem_bytes
    total_elems = 1
    for dim in shape:
        total_elems *= dim
    buf = torch.empty(total_elems + 2 * shift_elems, dtype=dtype, device=device)
    offset = shift_elems if (buf.data_ptr() % 32 == 0) else 0
    view = buf[offset : offset + total_elems].view(*shape)
    assert view.data_ptr() % 16 == 0 and view.data_ptr() % 32 != 0
    return buf, view


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_state_32b_alignment_helper(dtype: torch.dtype):
    """Verify _state_tensors_32b_aligned checks base pointer and pool slot stride."""
    elem_bytes = torch.empty((), dtype=dtype).element_size()
    shift_16b = 16 // elem_bytes
    slot_elems = 2 * 128 * 128

    aligned = torch.empty((2, 2, 128, 128), dtype=dtype)
    if aligned.data_ptr() % 32 == 0:
        assert fi_cute._state_tensors_32b_aligned(aligned, None)

    _buf, view_16b = _make_16b_only_view((1, 2, 128, 128), dtype, "cpu")
    assert not fi_cute._state_tensors_32b_aligned(view_16b)

    # Padded pool whose slot stride is 16B-aligned but NOT 32B-aligned.
    padded_stride0 = slot_elems + shift_16b
    pool_buf = torch.empty(2 * padded_stride0 + 2 * shift_16b, dtype=dtype)
    base = 0 if pool_buf.data_ptr() % 32 == 0 else shift_16b
    padded_pool = pool_buf[base:].as_strided(
        (2, 2, 128, 128), (padded_stride0, 128 * 128, 128, 1)
    )
    assert padded_pool.data_ptr() % 32 == 0
    assert (padded_pool.stride(0) * elem_bytes) % 16 == 0
    assert (padded_pool.stride(0) * elem_bytes) % 32 != 0
    assert not fi_cute._state_tensors_32b_aligned(padded_pool)


def test_unified_kernel_name_preserves_default_aot_name():
    """state_align_32=True keeps the AOT kernel name; False appends align16."""
    cutlass = pytest.importorskip("cutlass")
    from flashinfer.kda_kernels.kda_chunked_bt16 import _unified_kernel_name

    for state_dtype in (cutlass.BFloat16, cutlass.Float32):
        name_default = _unified_kernel_name(
            cutlass.BFloat16,
            state_dtype,
            cutlass.BFloat16,
            True,
            True,
            True,
            True,
            False,
            False,
            None,
            False,
        )
        name_true = _unified_kernel_name(
            cutlass.BFloat16,
            state_dtype,
            cutlass.BFloat16,
            True,
            True,
            True,
            True,
            False,
            False,
            None,
            False,
            state_align_32=True,
        )
        name_false = _unified_kernel_name(
            cutlass.BFloat16,
            state_dtype,
            cutlass.BFloat16,
            True,
            True,
            True,
            True,
            False,
            False,
            None,
            False,
            state_align_32=False,
        )
        assert name_default == name_true
        assert "align16" not in name_true
        assert name_false != name_true
        assert "align16" in name_false


@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("mode", ["engine", "decomp"])
def test_256b_state_io_bitwise_equal_to_16b_fallback(
    state_dtype: torch.dtype, mode: str
):
    """32B-aligned 256-bit state I/O must be bitwise identical to the 16B-aligned
    fallback across outputs, final state, and checkpoints (initial + interior)."""
    _require_sm10x_cute_dsl()
    torch.manual_seed(17)
    H = 16
    T = 2048
    cu = torch.tensor([0, T], dtype=torch.int64, device="cuda")
    q = (
        torch.randn(1, T, H, 128, dtype=torch.bfloat16, device="cuda") * 0.2
    ).contiguous()
    k = (
        torch.randn(1, T, H, 128, dtype=torch.bfloat16, device="cuda") * 0.2
    ).contiguous()
    v = (
        torch.randn(1, T, H, 128, dtype=torch.bfloat16, device="cuda") * 0.2
    ).contiguous()
    g = (
        -torch.rand(1, T, H, 128, dtype=torch.bfloat16, device="cuda") * 1.5 - 0.1
    ).contiguous()
    beta = (torch.rand(1, T, H, dtype=torch.bfloat16, device="cuda") * 0.3).contiguous()
    A_log = torch.zeros(H, dtype=torch.float32, device="cuda")
    dt_bias = torch.zeros(H, 128, dtype=torch.float32, device="cuda")

    init_32b = (
        torch.randn(1, H, 128, 128, dtype=state_dtype, device="cuda") * 0.1
    ).contiguous()
    assert init_32b.data_ptr() % 32 == 0
    _st_buf, init_16b = _make_16b_only_view((1, H, 128, 128), state_dtype, "cuda")
    init_16b.copy_(init_32b)

    ck_32b = torch.zeros(2, H, 128, 128, dtype=state_dtype, device="cuda")
    assert ck_32b.data_ptr() % 32 == 0
    _ck_buf, ck_16b = _make_16b_only_view((2, H, 128, 128), state_dtype, "cuda")
    ck_16b.zero_()
    ckpt_starts = torch.tensor([0, 2], dtype=torch.int64, device="cuda")

    with fi_cute.force_route(mode):
        o_32b, f_32b, _ = fi_kda.recurrent_kda(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            A_log=A_log,
            dt_bias=dt_bias,
            initial_state=init_32b.clone(),
            output_final_state=True,
            cu_seqlens=cu,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            beta_is_logit=True,
            lower_bound=-5.0,
            backend="cute-dsl",
            checkpoint_every_n_tokens=1024,
            state_checkpoints=ck_32b,
            checkpoint_cu_starts=ckpt_starts,
        )
        o_16b, f_16b, _ = fi_kda.recurrent_kda(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            A_log=A_log,
            dt_bias=dt_bias,
            initial_state=init_16b,
            output_final_state=True,
            cu_seqlens=cu,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            beta_is_logit=True,
            lower_bound=-5.0,
            backend="cute-dsl",
            checkpoint_every_n_tokens=1024,
            state_checkpoints=ck_16b,
            checkpoint_cu_starts=ckpt_starts,
        )

    assert torch.equal(o_32b, o_16b)
    assert torch.equal(f_32b, f_16b)
    assert torch.equal(ck_32b, ck_16b)


@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
def test_256b_zero_init_state_with_checkpoints_bitwise_equal(
    state_dtype: torch.dtype,
):
    """When initial_state is None, 256-bit zero-fill checkpoint stores must match
    the 16B-aligned fallback bit for bit."""
    _require_sm10x_cute_dsl()
    torch.manual_seed(23)
    H = 8
    T = 1024
    cu = torch.tensor([0, T], dtype=torch.int64, device="cuda")
    q = (
        torch.randn(1, T, H, 128, dtype=torch.bfloat16, device="cuda") * 0.2
    ).contiguous()
    k = (
        torch.randn(1, T, H, 128, dtype=torch.bfloat16, device="cuda") * 0.2
    ).contiguous()
    v = (
        torch.randn(1, T, H, 128, dtype=torch.bfloat16, device="cuda") * 0.2
    ).contiguous()
    g = (
        -torch.rand(1, T, H, 128, dtype=torch.bfloat16, device="cuda") * 1.5 - 0.1
    ).contiguous()
    beta = (torch.rand(1, T, H, dtype=torch.bfloat16, device="cuda") * 0.3).contiguous()
    A_log = torch.zeros(H, dtype=torch.float32, device="cuda")
    dt_bias = torch.zeros(H, 128, dtype=torch.float32, device="cuda")

    ck_32b = torch.full((2, H, 128, 128), 7.0, dtype=state_dtype, device="cuda")
    _ck_buf, ck_16b = _make_16b_only_view((2, H, 128, 128), state_dtype, "cuda")
    ck_16b.fill_(7.0)
    ckpt_starts = torch.tensor([0, 2], dtype=torch.int64, device="cuda")

    with fi_cute.force_route("engine"):
        o_32b, f_32b, _ = fi_kda.recurrent_kda(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            A_log=A_log,
            dt_bias=dt_bias,
            initial_state=None,
            output_final_state=True,
            cu_seqlens=cu,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            beta_is_logit=True,
            lower_bound=-5.0,
            backend="cute-dsl",
            checkpoint_every_n_tokens=512,
            state_checkpoints=ck_32b,
            checkpoint_cu_starts=ckpt_starts,
        )
        o_16b, f_16b, _ = fi_kda.recurrent_kda(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            A_log=A_log,
            dt_bias=dt_bias,
            initial_state=None,
            output_final_state=True,
            cu_seqlens=cu,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            beta_is_logit=True,
            lower_bound=-5.0,
            backend="cute-dsl",
            checkpoint_every_n_tokens=512,
            state_checkpoints=ck_16b,
            checkpoint_cu_starts=ckpt_starts,
        )

    assert torch.count_nonzero(ck_32b[0]).item() == 0
    assert torch.equal(o_32b, o_16b)
    assert torch.equal(f_32b, f_16b)
    assert torch.equal(ck_32b, ck_16b)


@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
def test_256b_state_io_explicit_workspace(state_dtype: torch.dtype):
    """Explicit RecurrentKDAPrefillWorkspace path produces bitwise identical
    results on the 256-bit state I/O route."""
    _require_sm10x_cute_dsl()
    torch.manual_seed(31)
    H = 16
    T = 2048
    cu = torch.tensor([0, T], dtype=torch.int64, device="cuda")
    q = (
        torch.randn(1, T, H, 128, dtype=torch.bfloat16, device="cuda") * 0.2
    ).contiguous()
    k = (
        torch.randn(1, T, H, 128, dtype=torch.bfloat16, device="cuda") * 0.2
    ).contiguous()
    v = (
        torch.randn(1, T, H, 128, dtype=torch.bfloat16, device="cuda") * 0.2
    ).contiguous()
    g = (
        -torch.rand(1, T, H, 128, dtype=torch.bfloat16, device="cuda") * 1.5 - 0.1
    ).contiguous()
    beta = (torch.rand(1, T, H, dtype=torch.bfloat16, device="cuda") * 0.3).contiguous()
    A_log = torch.zeros(H, dtype=torch.float32, device="cuda")
    dt_bias = torch.zeros(H, 128, dtype=torch.float32, device="cuda")
    init = (
        torch.randn(1, H, 128, 128, dtype=state_dtype, device="cuda") * 0.1
    ).contiguous()

    o_ref, f_ref = fi_kda.recurrent_kda(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        A_log=A_log,
        dt_bias=dt_bias,
        initial_state=init.clone(),
        output_final_state=True,
        cu_seqlens=cu,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        beta_is_logit=True,
        lower_bound=-5.0,
        backend="cute-dsl",
    )

    ws = RecurrentKDAPrefillWorkspace(q.device)
    out_buf = torch.empty_like(v)
    o_ws, f_ws = fi_kda.recurrent_kda(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        A_log=A_log,
        dt_bias=dt_bias,
        initial_state=init.clone(),
        output_final_state=True,
        cu_seqlens=cu,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        beta_is_logit=True,
        lower_bound=-5.0,
        backend="cute-dsl",
        output=out_buf,
        prefill_workspace=ws,
    )
    assert o_ws.data_ptr() == out_buf.data_ptr()
    assert torch.equal(o_ws, o_ref)
    assert torch.equal(f_ws, f_ref)
