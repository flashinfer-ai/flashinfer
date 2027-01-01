"""
Copyright (c) 2026 by FlashInfer team.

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

"""Tests for SM100/SM103 CuTe-DSL KDA prefill with FP16 recurrent state."""

import pytest
import torch

from flashinfer import kda as fi_kda
from flashinfer import kda_prefill_cute as fi_cute
from flashinfer.utils import get_compute_capability


def _require_sm10x_cute_dsl():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    cc = get_compute_capability(torch.device("cuda"))
    if cc not in ((10, 0), (10, 3)):
        pytest.skip(f"SM100/SM103 required, got {cc}")
    if not fi_cute._is_cute_dsl_kda_runtime_available():
        pytest.skip("CuTe-DSL KDA runtime not available")


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float(), b.float()
    return float(
        torch.linalg.vector_norm(af - bf)
        / torch.linalg.vector_norm(bf).clamp_min(1e-12)
    )


@pytest.mark.parametrize("heads", [8, 16, 48, 96])
@pytest.mark.parametrize("tokens", [2048, 8192, 32768])
def test_fp16_state_auto_routing_never_selects_bf16_or_fp32_only_backends(
    heads: int, tokens: int
):
    """FP16 state must route to cute-dsl, never cake, small-bh, cudnn, or persistent."""
    _require_sm10x_cute_dsl()
    q = torch.empty(1, tokens, heads, 128, dtype=torch.bfloat16, device="cuda")
    st = torch.empty(1, heads, 128, 128, dtype=torch.float16, device="cuda")
    cu = torch.tensor([0, tokens], dtype=torch.int64, device="cuda")
    backend = fi_kda._select_kda_prefill_backend(q, st, cu, allow_cudnn=True)
    assert backend == "cute-dsl", f"Unexpected backend {backend!r} for FP16 state"


@pytest.mark.parametrize("mode", ["engine", "decomp"])
def test_fp16_state_indexed_and_checkpoints_parity_vs_fp32(mode: str):
    """Verify FP16 state with ssm_state_indices and checkpoint_state_indices."""
    _require_sm10x_cute_dsl()
    torch.manual_seed(42)
    H = 48
    cu = torch.tensor([0, 2048, 6144], dtype=torch.int64, device="cuda")
    T_tot = 6144
    q = (torch.randn(1, T_tot, H, 128, dtype=torch.bfloat16, device="cuda") * 0.2).contiguous()
    k = (torch.randn(1, T_tot, H, 128, dtype=torch.bfloat16, device="cuda") * 0.2).contiguous()
    v = (torch.randn(1, T_tot, H, 128, dtype=torch.bfloat16, device="cuda") * 0.2).contiguous()
    g = (-torch.rand(1, T_tot, H, 128, dtype=torch.bfloat16, device="cuda") * 1.5 - 0.1).contiguous()
    beta = (torch.rand(1, T_tot, H, dtype=torch.bfloat16, device="cuda") * 0.3).contiguous()
    A_log = torch.zeros(H, dtype=torch.float32, device="cuda")
    dt_bias = torch.zeros(H, 128, dtype=torch.float32, device="cuda")

    init32 = (torch.randn(4, H, 128, 128, dtype=torch.float32, device="cuda") * 0.1).contiguous()
    init16 = init32.to(torch.float16).contiguous()
    s_idx = torch.tensor([3, 1], dtype=torch.int32, device="cuda")
    ckpt_every = 1024
    ckpt_starts = torch.tensor([0, 2, 6], dtype=torch.int64, device="cuda")
    ckpt_idx = torch.tensor([0, -1, 1, 2, -1, 3], dtype=torch.int32, device="cuda")
    ck32 = torch.zeros(4, H, 128, 128, dtype=torch.float32, device="cuda")
    ck16 = torch.zeros(4, H, 128, 128, dtype=torch.float16, device="cuda")

    with fi_cute.force_route(mode):
        o32, f32, _ = fi_kda.recurrent_kda(
            q=q, k=k, v=v, g=g, beta=beta, A_log=A_log, dt_bias=dt_bias,
            initial_state=init32.clone(), output_final_state=True, cu_seqlens=cu,
            ssm_state_indices=s_idx, use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True, beta_is_logit=True, lower_bound=-5.0,
            checkpoint_every_n_tokens=ckpt_every, state_checkpoints=ck32,
            checkpoint_cu_starts=ckpt_starts, checkpoint_state_indices=ckpt_idx,
        )
        o16, f16, _ = fi_kda.recurrent_kda(
            q=q, k=k, v=v, g=g, beta=beta, A_log=A_log, dt_bias=dt_bias,
            initial_state=init16.clone(), output_final_state=True, cu_seqlens=cu,
            ssm_state_indices=s_idx, use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True, beta_is_logit=True, lower_bound=-5.0,
            checkpoint_every_n_tokens=ckpt_every, state_checkpoints=ck16,
            checkpoint_cu_starts=ckpt_starts, checkpoint_state_indices=ckpt_idx,
        )

    assert f16.dtype == torch.float16
    assert ck16.dtype == torch.float16
    assert _rel_l2(o16, o32) < 1e-3
    assert _rel_l2(f16[s_idx], f32[s_idx]) < 1e-3
    assert _rel_l2(ck16, ck32) < 1e-3


def test_fp16_state_single_sequence_warm_and_workspace():
    """Verify 1-sequence warm FP16 (no checkpoints) and explicit workspace path."""
    _require_sm10x_cute_dsl()
    torch.manual_seed(7)
    H = 48
    T = 4096
    cu = torch.tensor([0, T], dtype=torch.int64, device="cuda")
    q = (torch.randn(1, T, H, 128, dtype=torch.bfloat16, device="cuda") * 0.2).contiguous()
    k = (torch.randn(1, T, H, 128, dtype=torch.bfloat16, device="cuda") * 0.2).contiguous()
    v = (torch.randn(1, T, H, 128, dtype=torch.bfloat16, device="cuda") * 0.2).contiguous()
    g = (-torch.rand(1, T, H, 128, dtype=torch.bfloat16, device="cuda") * 1.5 - 0.1).contiguous()
    beta = (torch.rand(1, T, H, dtype=torch.bfloat16, device="cuda") * 0.3).contiguous()
    A_log = torch.zeros(H, dtype=torch.float32, device="cuda")
    dt_bias = torch.zeros(H, 128, dtype=torch.float32, device="cuda")
    init32 = (torch.randn(1, H, 128, 128, dtype=torch.float32, device="cuda") * 0.1).contiguous()
    init16 = init32.to(torch.float16).contiguous()

    o32, f32 = fi_kda.recurrent_kda(
        q=q, k=k, v=v, g=g, beta=beta, A_log=A_log, dt_bias=dt_bias,
        initial_state=init32.clone(), output_final_state=True, cu_seqlens=cu,
        use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
        beta_is_logit=True, lower_bound=-5.0, backend="cute-dsl",
    )
    o16, f16 = fi_kda.recurrent_kda(
        q=q, k=k, v=v, g=g, beta=beta, A_log=A_log, dt_bias=dt_bias,
        initial_state=init16.clone(), output_final_state=True, cu_seqlens=cu,
        use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
        beta_is_logit=True, lower_bound=-5.0,
    )
    assert f16.dtype == torch.float16
    assert _rel_l2(o16, o32) < 1e-3
    assert _rel_l2(f16, f32) < 1e-3

    # Verify RecurrentKDAPrefillWorkspace / CUDA-graph-style explicit workspace path
    if hasattr(fi_kda, "RecurrentKDAPrefillWorkspace"):
        ws = fi_kda.RecurrentKDAPrefillWorkspace(
            torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device="cuda")
        )
        out_buf = torch.empty_like(v)
        o_ws, f_ws = fi_kda.recurrent_kda(
            q=q, k=k, v=v, g=g, beta=beta, A_log=A_log, dt_bias=dt_bias,
            initial_state=init16.clone(), output_final_state=True, cu_seqlens=cu,
            use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
            beta_is_logit=True, lower_bound=-5.0,
            output=out_buf, prefill_workspace=ws,
        )
        assert o_ws.data_ptr() == out_buf.data_ptr()
        assert _rel_l2(o_ws, o16) < 1e-5
        assert _rel_l2(f_ws, f16) < 1e-5


@pytest.mark.parametrize("mode", ["engine", "decomp"])
def test_fp16_state_16byte_aligned_fallback_and_parity(mode: str):
    """16B-aligned (non-32B-aligned) FP16 state/checkpoints must remain eligible
    and fall back cleanly from the 256-bit path to the standard CuTe-DSL path
    with FP32 parity, while <16B alignment is rejected."""
    _require_sm10x_cute_dsl()
    torch.manual_seed(17)
    H = 16
    T = 2048
    cu = torch.tensor([0, T], dtype=torch.int64, device="cuda")
    q = (torch.randn(1, T, H, 128, dtype=torch.bfloat16, device="cuda") * 0.2).contiguous()
    k = (torch.randn(1, T, H, 128, dtype=torch.bfloat16, device="cuda") * 0.2).contiguous()
    v = (torch.randn(1, T, H, 128, dtype=torch.bfloat16, device="cuda") * 0.2).contiguous()
    g = (-torch.rand(1, T, H, 128, dtype=torch.bfloat16, device="cuda") * 1.5 - 0.1).contiguous()
    beta = (torch.rand(1, T, H, dtype=torch.bfloat16, device="cuda") * 0.3).contiguous()
    A_log = torch.zeros(H, dtype=torch.float32, device="cuda")
    dt_bias = torch.zeros(H, 128, dtype=torch.float32, device="cuda")

    base_elems = H * 128 * 128
    # Shift by 8 FP16 elements (16 bytes): 16B-aligned, NOT 32B-aligned.
    # Shift by 4 FP16 elements (8 bytes): <16B-aligned, must be rejected.
    buf = torch.empty(base_elems + 16, dtype=torch.float16, device="cuda")
    init32 = (torch.randn(1, H, 128, 128, dtype=torch.float32, device="cuda") * 0.1).contiguous()
    st_16b = buf[8 : 8 + base_elems].view(1, H, 128, 128)
    st_16b.copy_(init32.to(torch.float16))
    st_8b = buf[4 : 4 + base_elems].view(1, H, 128, 128)
    assert st_16b.data_ptr() % 16 == 0 and st_16b.data_ptr() % 32 != 0
    assert st_8b.data_ptr() % 16 != 0

    ckpt_buf = torch.empty(2 * base_elems + 16, dtype=torch.float16, device="cuda")
    ck_16b = ckpt_buf[8 : 8 + 2 * base_elems].view(2, H, 128, 128)
    ck_16b.zero_()
    ck_8b = ckpt_buf[4 : 4 + 2 * base_elems].view(2, H, 128, 128)
    ck32 = torch.zeros(2, H, 128, 128, dtype=torch.float32, device="cuda")
    ckpt_starts = torch.tensor([0, 2], dtype=torch.int64, device="cuda")

    common = dict(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        A_log=A_log,
        dt_bias=dt_bias,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        lower_bound=-5.0,
        cu_seqlens=cu,
        seq_order=None,
        ssm_state_indices=None,
        num_spec_tokens=None,
        num_accepted_tokens=None,
        output=None,
        initial_state_source=None,
        initial_state_indices=None,
        beta_is_logit=True,
        checkpoint_cu_starts=ckpt_starts,
        checkpoint_every_n_tokens=1024,
        checkpoint_state_indices=None,
    )
    assert fi_cute._is_cute_dsl_kda_prefill_eligible(
        initial_state=st_16b, state_checkpoints=ck_16b, **common
    )
    assert not fi_cute._is_cute_dsl_kda_prefill_eligible(
        initial_state=st_8b, state_checkpoints=ck_16b, **common
    )
    assert not fi_cute._is_cute_dsl_kda_prefill_eligible(
        initial_state=st_16b, state_checkpoints=ck_8b, **common
    )

    with fi_cute.force_route(mode):
        o32, f32, _ = fi_kda.recurrent_kda(
            q=q, k=k, v=v, g=g, beta=beta, A_log=A_log, dt_bias=dt_bias,
            initial_state=init32.clone(), output_final_state=True, cu_seqlens=cu,
            use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
            beta_is_logit=True, lower_bound=-5.0,
            checkpoint_every_n_tokens=1024, state_checkpoints=ck32,
            checkpoint_cu_starts=ckpt_starts,
        )
        o16, f16, _ = fi_kda.recurrent_kda(
            q=q, k=k, v=v, g=g, beta=beta, A_log=A_log, dt_bias=dt_bias,
            initial_state=st_16b, output_final_state=True, cu_seqlens=cu,
            use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
            beta_is_logit=True, lower_bound=-5.0,
            checkpoint_every_n_tokens=1024, state_checkpoints=ck_16b,
            checkpoint_cu_starts=ckpt_starts,
        )

    assert f16.dtype == torch.float16
    assert _rel_l2(o16, o32) < 1e-3
    assert _rel_l2(f16, f32) < 1e-3
    assert _rel_l2(ck_16b, ck32) < 1e-3
