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

import pytest
import torch

import flashinfer


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_merge_state_nan_and_empty_lse_semantics(dtype):
    """MergeState* kernels must propagate NaN LSEs while preserving -inf empty states."""
    seq_len, num_heads, head_dim = 4, 2, 64
    device = "cuda:0"
    v_ones = torch.ones((seq_len, num_heads, head_dim), dtype=dtype, device=device)
    v_twos = torch.full((seq_len, num_heads, head_dim), 2.0, dtype=dtype, device=device)

    s_nan = torch.full(
        (seq_len, num_heads), float("nan"), dtype=torch.float32, device=device
    )
    s_fin = torch.full((seq_len, num_heads), 1.5, dtype=torch.float32, device=device)
    s_ninf = torch.full(
        (seq_len, num_heads), float("-inf"), dtype=torch.float32, device=device
    )

    # 1. merge_state: NaN in either or both inputs must propagate to v and s.
    for sa, sb in ((s_nan, s_nan), (s_nan, s_fin), (s_fin, s_nan), (s_nan, s_ninf)):
        vm, sm = flashinfer.merge_state(v_ones, sa, v_twos, sb)
        assert torch.isnan(vm).all()
        assert torch.isnan(sm).all()

    # Empty states (-inf, -inf) keep zero output and -inf LSE; (-inf, finite) keeps finite.
    vm_empty, sm_empty = flashinfer.merge_state(v_ones, s_ninf, v_twos, s_ninf)
    assert torch.equal(vm_empty, torch.zeros_like(vm_empty))
    assert torch.isneginf(sm_empty).all()
    vm_one, sm_one = flashinfer.merge_state(v_ones, s_ninf, v_twos, s_fin)
    torch.testing.assert_close(vm_one, v_twos, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(sm_one, s_fin, rtol=1e-3, atol=1e-3)

    # Empty states (-inf) with NaN V must not poison pairwise merge_state.
    v_nan = torch.full(
        (seq_len, num_heads, head_dim), float("nan"), dtype=dtype, device=device
    )
    vm_empty_nan, sm_empty_nan = flashinfer.merge_state(v_nan, s_ninf, v_nan, s_ninf)
    assert torch.equal(vm_empty_nan, torch.zeros_like(vm_empty_nan))
    assert torch.isneginf(sm_empty_nan).all()
    vm_ninf_a, sm_ninf_a = flashinfer.merge_state(v_nan, s_ninf, v_twos, s_fin)
    torch.testing.assert_close(vm_ninf_a, v_twos, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(sm_ninf_a, s_fin, rtol=1e-3, atol=1e-3)
    vm_ninf_b, sm_ninf_b = flashinfer.merge_state(v_ones, s_fin, v_nan, s_ninf)
    torch.testing.assert_close(vm_ninf_b, v_ones, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(sm_ninf_b, s_fin, rtol=1e-3, atol=1e-3)
    vm_ninf_nan, sm_ninf_nan = flashinfer.merge_state(v_nan, s_ninf, v_twos, s_nan)
    assert torch.isnan(vm_ninf_nan).all()
    assert torch.isnan(sm_ninf_nan).all()

    # 2. merge_state_in_place: NaN propagates on unmasked rows; masked rows stay unchanged.
    for sa, sb in (
        (s_nan, s_nan),
        (s_nan, s_fin),
        (s_fin, s_nan),
        (s_nan, s_ninf),
        (s_ninf, s_nan),
    ):
        v_buf = v_ones.clone()
        s_buf = sa.clone()
        flashinfer.merge_state_in_place(v_buf, s_buf, v_twos, sb)
        assert torch.isnan(v_buf).all()
        assert torch.isnan(s_buf).all()

    v_masked = v_ones.clone()
    s_masked = s_fin.clone()
    mask = torch.tensor([True, False, True, False], dtype=torch.bool, device=device)
    flashinfer.merge_state_in_place(v_masked, s_masked, v_twos, s_nan, mask=mask)
    assert torch.isnan(v_masked[mask]).all()
    assert torch.isnan(s_masked[mask]).all()
    torch.testing.assert_close(v_masked[~mask], v_ones[~mask])
    torch.testing.assert_close(s_masked[~mask], s_fin[~mask])

    v_empty = v_nan.clone()
    s_empty = s_ninf.clone()
    flashinfer.merge_state_in_place(v_empty, s_empty, v_nan, s_ninf)
    assert torch.equal(v_empty, torch.zeros_like(v_empty))
    assert torch.isneginf(s_empty).all()

    v_empty_fin = v_nan.clone()
    s_empty_fin = s_ninf.clone()
    flashinfer.merge_state_in_place(v_empty_fin, s_empty_fin, v_twos, s_fin)
    torch.testing.assert_close(v_empty_fin, v_twos, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(s_empty_fin, s_fin, rtol=1e-3, atol=1e-3)

    v_fin_empty = v_ones.clone()
    s_fin_empty = s_fin.clone()
    flashinfer.merge_state_in_place(v_fin_empty, s_fin_empty, v_nan, s_ninf)
    torch.testing.assert_close(v_fin_empty, v_ones, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(s_fin_empty, s_fin, rtol=1e-3, atol=1e-3)

    # 3. merge_states (both small and large num_index_sets paths).
    for num_states in (2, 32):
        v_multi = torch.ones(
            (seq_len, num_states, num_heads, head_dim), dtype=dtype, device=device
        )

        # All-NaN LSE
        s_all_nan = torch.full(
            (seq_len, num_states, num_heads),
            float("nan"),
            dtype=torch.float32,
            device=device,
        )
        vm, sm = flashinfer.merge_states(v_multi, s_all_nan)
        assert torch.isnan(vm).all()
        assert torch.isnan(sm).all()

        # Single NaN mixed with finite states
        s_mix = torch.full(
            (seq_len, num_states, num_heads), 1.0, dtype=torch.float32, device=device
        )
        s_mix[:, -1, :] = float("nan")
        vm_mix, sm_mix = flashinfer.merge_states(v_multi, s_mix)
        assert torch.isnan(vm_mix).all()
        assert torch.isnan(sm_mix).all()

        # All -inf empty states (including NaN V)
        v_all_nan = torch.full(
            (seq_len, num_states, num_heads, head_dim),
            float("nan"),
            dtype=dtype,
            device=device,
        )
        s_all_ninf = torch.full(
            (seq_len, num_states, num_heads),
            float("-inf"),
            dtype=torch.float32,
            device=device,
        )
        vm_ninf, sm_ninf = flashinfer.merge_states(v_all_nan, s_all_ninf)
        assert torch.equal(vm_ninf, torch.zeros_like(vm_ninf))
        assert torch.isneginf(sm_ninf).all()

        # Empty states (-inf) with NaN V mixed with a finite state
        v_mix_ninf = v_all_nan.clone()
        v_mix_ninf[:, -1, :, :] = 2.0
        s_mix_ninf = s_all_ninf.clone()
        s_mix_ninf[:, -1, :] = 1.5
        vm_mix_ninf, sm_mix_ninf = flashinfer.merge_states(v_mix_ninf, s_mix_ninf)
        torch.testing.assert_close(vm_mix_ninf, v_twos, rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(sm_mix_ninf, s_fin, rtol=1e-3, atol=1e-3)

    # 4. merge_states single-state path: both seq_len == 1 (large kernel) and
    # seq_len > 1 (MergeStatesKernel num_index_sets == 1 fast path) must
    # propagate NaN LSE to both values and LSE, zero out -inf empty states
    # (even when V is NaN), and preserve finite copies.
    for single_seq_len in (1, seq_len):
        v_single = torch.full(
            (single_seq_len, 1, num_heads, head_dim), 3.0, dtype=dtype, device=device
        )
        s_single_nan = torch.full(
            (single_seq_len, 1, num_heads),
            float("nan"),
            dtype=torch.float32,
            device=device,
        )
        vm_s_nan, sm_s_nan = flashinfer.merge_states(v_single, s_single_nan)
        assert torch.isnan(vm_s_nan).all()
        assert torch.isnan(sm_s_nan).all()

        v_single_nan = torch.full(
            (single_seq_len, 1, num_heads, head_dim),
            float("nan"),
            dtype=dtype,
            device=device,
        )
        s_single_ninf = torch.full(
            (single_seq_len, 1, num_heads),
            float("-inf"),
            dtype=torch.float32,
            device=device,
        )
        vm_s_ninf, sm_s_ninf = flashinfer.merge_states(v_single_nan, s_single_ninf)
        assert torch.equal(vm_s_ninf, torch.zeros_like(vm_s_ninf))
        assert torch.isneginf(sm_s_ninf).all()

        s_single_fin = torch.full(
            (single_seq_len, 1, num_heads), 1.5, dtype=torch.float32, device=device
        )
        vm_s_fin, sm_s_fin = flashinfer.merge_states(v_single, s_single_fin)
        torch.testing.assert_close(vm_s_fin, v_single[:, 0])
        torch.testing.assert_close(sm_s_fin, s_single_fin[:, 0])

    # Mixed NaN, -inf, and finite rows on the single-state fast path (seq_len > 1).
    v_single_mix = torch.full(
        (seq_len, 1, num_heads, head_dim), 3.0, dtype=dtype, device=device
    )
    s_single_mix = torch.full(
        (seq_len, 1, num_heads), 1.5, dtype=torch.float32, device=device
    )
    s_single_mix[0, 0, :] = float("nan")
    v_single_mix[2, 0, :, :] = float("nan")
    s_single_mix[2, 0, :] = float("-inf")
    vm_s_mix, sm_s_mix = flashinfer.merge_states(v_single_mix, s_single_mix)
    assert torch.isnan(vm_s_mix[0]).all()
    assert torch.isnan(sm_s_mix[0]).all()
    assert torch.equal(vm_s_mix[2], torch.zeros_like(vm_s_mix[2]))
    assert torch.isneginf(sm_s_mix[2]).all()
    torch.testing.assert_close(vm_s_mix[1::2], v_single_mix[1::2, 0])
    torch.testing.assert_close(sm_s_mix[1::2], s_single_mix[1::2, 0])
