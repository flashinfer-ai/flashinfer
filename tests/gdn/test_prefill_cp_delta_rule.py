"""
Copyright (c) 2025 by FlashInfer team.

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

# ruff: noqa: B008

import os
import random
import math
import sys

import pytest
import torch

from .reference_delta_rule import exclusive_cumsum
from . import reference_delta_rule as reference
from flashinfer.utils import (
    get_compute_capability,
    is_sm90a_supported,
    is_sm100a_supported,
    is_sm12x_supported,
)

if torch.cuda.is_available() and is_sm90a_supported(torch.device("cuda")):
    from flashinfer.gdn_kernels.delta_rule_dsl.delta_rule_cp_sm90 import (
        cp_delta_rule_dsl_sm90 as cp_delta_rule_dsl,
        cp_delta_rule_fixup_dsl_sm90 as cp_delta_rule_fixup_dsl,
        cp_delta_rule_mn_precompute_dsl_sm90 as cp_delta_rule_mn_precompute_dsl,
        cp_delta_rule_prefill_dsl_sm90 as cp_delta_rule_prefill_dsl,
        cp_delta_rule_t_precompute_dsl_sm90 as cp_delta_rule_t_precompute_dsl,
    )
elif (
    torch.cuda.is_available()
    and (
        is_sm100a_supported(torch.device("cuda"))
        or get_compute_capability(torch.device("cuda"))[0] == 11
    )
    and torch.version.cuda is not None
    and int(torch.version.cuda.split(".")[0]) >= 13
):
    from flashinfer.gdn_kernels.blackwell.gdn_cp_prefill import (
        cp_delta_rule_dsl_sm100 as cp_delta_rule_dsl,
        cp_delta_rule_fixup_dsl_sm100 as cp_delta_rule_fixup_dsl,
        cp_delta_rule_mn_precompute_dsl_sm100 as cp_delta_rule_mn_precompute_dsl,
        cp_delta_rule_prefill_dsl_sm100 as cp_delta_rule_prefill_dsl,
        cp_delta_rule_t_precompute_dsl_sm100 as cp_delta_rule_t_precompute_dsl,
    )
elif torch.cuda.is_available() and is_sm12x_supported(torch.device("cuda")):
    from flashinfer.gdn_kernels.delta_rule_dsl.delta_rule_cp_sm120 import (
        cp_delta_rule_dsl_sm120 as cp_delta_rule_dsl,
        cp_delta_rule_fixup_dsl_sm120 as cp_delta_rule_fixup_dsl,
        cp_delta_rule_mn_precompute_dsl_sm120 as cp_delta_rule_mn_precompute_dsl,
        cp_delta_rule_prefill_dsl_sm120 as cp_delta_rule_prefill_dsl,
        cp_delta_rule_t_precompute_dsl_sm120 as cp_delta_rule_t_precompute_dsl,
    )
elif torch.cuda.is_available() and get_compute_capability(torch.device("cuda"))[0] == 8:
    from flashinfer.gdn_kernels.delta_rule_dsl.delta_rule_cp_sm80 import (
        cp_delta_rule_dsl_sm80 as cp_delta_rule_dsl,
        cp_delta_rule_fixup_dsl_sm80 as cp_delta_rule_fixup_dsl,
        cp_delta_rule_mn_precompute_dsl_sm80 as cp_delta_rule_mn_precompute_dsl,
        cp_delta_rule_prefill_dsl_sm80 as cp_delta_rule_prefill_dsl,
        cp_delta_rule_t_precompute_dsl_sm80 as cp_delta_rule_t_precompute_dsl,
    )
else:
    cp_delta_rule_dsl = None
    cp_delta_rule_fixup_dsl = None
    cp_delta_rule_mn_precompute_dsl = None
    cp_delta_rule_prefill_dsl = None
    cp_delta_rule_t_precompute_dsl = None

from flashinfer.gdn_kernels.delta_rule_dsl.varlen_helper import (
    CP_CHUNK_LEN_GRANULARITY,
    chunk_bound_host,
    clear_cp_plans,
    cp_plan_key,
    workspace_num_chunks_host,
)
from flashinfer.gdn_prefill import chunk_gated_delta_rule


FIXUP_TF32_ATOL = 2e-3
FIXUP_TF32_RTOL = 2e-3
FIXUP_KERNEL_KINDS = ["simt_row4", "simt_row8", "hmma"]
if torch.cuda.is_available() and get_compute_capability(torch.device("cuda"))[0] == 8:
    # The HMMA fixup hands its math warps extra registers with `setmaxnreg`,
    # which SM8x does not have.
    FIXUP_KERNEL_KINDS = ["simt_row4", "simt_row8"]


def _skip_if_cp_unsupported():
    """Skip test if context parallelism is unsupported."""
    device = torch.device("cuda")
    if is_sm100a_supported(device) or get_compute_capability(device)[0] == 11:
        cuda_major = int(torch.version.cuda.split(".")[0]) if torch.version.cuda else 0
        if cuda_major < 13:
            pytest.skip(
                f"SM100/SM110 CP GDN prefill requires CUDA 13+, got {torch.version.cuda}"
            )
        return
    if not (
        get_compute_capability(device)[0] == 8
        or is_sm90a_supported(device)
        or is_sm12x_supported(device)
    ):
        pytest.skip("CP GDN prefill requires SM8x, SM90, SM100, SM110, or SM12x")


def _seed_all(seed):
    random.seed(seed)
    torch.random.manual_seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def _make_cu_seqlens(seq_lens, device):
    return torch.tensor(exclusive_cumsum(seq_lens), dtype=torch.int64, device=device)


def _make_gates(total_seqlen, num_heads, baseline, device):
    return (
        baseline
        + (1.0 - baseline)
        * torch.rand(total_seqlen, num_heads, dtype=torch.float32, device=device)
    ).contiguous()


@torch.inference_mode()
def _run_cp_kernel_chain(
    q,
    k,
    v,
    alpha,
    beta,
    cu_seqlens,
    total_seqlen,
    max_seqlen,
    cp_chunk_len,
    scale,
    initial_state=None,
):
    t = cp_delta_rule_t_precompute_dsl(
        k, beta, cu_seqlens, total_seqlen, max_seqlen=max_seqlen
    )
    local_transfer, local_state = cp_delta_rule_mn_precompute_dsl(
        k,
        v,
        t,
        alpha,
        cu_seqlens,
        total_seqlen,
        cp_chunk_len=cp_chunk_len,
        max_seqlen=max_seqlen,
    )
    fixed_state = cp_delta_rule_fixup_dsl(
        local_transfer,
        local_state,
        cu_seqlens,
        total_seqlen,
        cp_chunk_len=cp_chunk_len,
        initial_state=initial_state,
    )

    our_o = torch.empty(
        (total_seqlen, max(q.shape[1], v.shape[1]), q.shape[2]),
        dtype=q.dtype,
        device=q.device,
    )
    our_state = torch.empty(
        cu_seqlens.numel() - 1,
        max(q.shape[1], v.shape[1]),
        q.shape[2],
        q.shape[2],
        dtype=torch.float32,
        device=q.device,
    )
    cp_delta_rule_prefill_dsl(
        our_o,
        our_state,
        q,
        k,
        v,
        t,
        fixed_state,
        alpha,
        scale,
        cu_seqlens,
        total_seqlen,
        cp_chunk_len=cp_chunk_len,
        max_seqlen=max_seqlen,
        initial_state=initial_state,
    )
    return our_o, our_state


@torch.inference_mode()
def _run_non_cp_prefill(q, k, v, alpha, beta, cu_seqlens, scale, initial_state=None):
    ref_o = torch.empty(
        (q.shape[0], max(q.shape[1], v.shape[1]), q.shape[2]),
        dtype=q.dtype,
        device=q.device,
    )
    ref_state = torch.empty(
        cu_seqlens.numel() - 1,
        max(q.shape[1], v.shape[1]),
        q.shape[2],
        q.shape[2],
        dtype=torch.float32,
        device=q.device,
    )
    chunk_gated_delta_rule(
        q,
        k,
        v,
        alpha,
        beta,
        scale,
        initial_state,
        True,
        cu_seqlens,
        use_qk_l2norm_in_kernel=False,
        output=ref_o,
        output_state=ref_state,
        use_cp=False,
    )
    return ref_o, ref_state


@torch.inference_mode()
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("seq_lens", [[128], [192, 64], [2048], [1025], [9999, 6553]])
@pytest.mark.parametrize("gate_baseline", [1.0, 0.9, 0.9995])
def test_cp_delta_rule_t_precompute(
    qkv_factory,
    dtype,
    seq_lens,
    gate_baseline,
    seed=int(os.environ.get("SEED", "0")),
):
    _skip_if_cp_unsupported()
    _seed_all(seed)
    device = torch.device("cuda")
    dtype = getattr(torch, dtype)
    num_heads = 1
    head_size = 128
    total_seqlen = sum(seq_lens)
    max_seqlen = max(seq_lens)
    cu_seqlens = _make_cu_seqlens(seq_lens, device)

    with torch.device(device):
        _, k, _ = qkv_factory(
            seq_lens, num_heads, num_heads, num_heads, head_size, dtype=dtype
        )
    k = torch.nn.functional.normalize(k.float(), p=2.0, dim=-1).to(dtype).contiguous()
    beta = _make_gates(total_seqlen, num_heads, gate_baseline, device)

    our_t = cp_delta_rule_t_precompute_dsl(
        k, beta, cu_seqlens, total_seqlen, max_seqlen=max_seqlen
    )
    torch.cuda.synchronize()

    assert our_t.shape == (
        workspace_num_chunks_host(cu_seqlens.cpu(), 64, total_seqlen),
        num_heads,
        64,
        64,
    )
    for seq_idx, _ in enumerate(seq_lens):
        seq_start = int(cu_seqlens[seq_idx].item())
        seq_end = int(cu_seqlens[seq_idx + 1].item())
        t_start = chunk_bound_host(seq_idx, seq_start, 64)
        ref_t = reference.precompute_blockwise_cp_delta_rule_t(
            k[seq_start:seq_end],
            beta[seq_start:seq_end],
            block_size=64,
            kv_dtype=torch.float32,
            t_dtype=dtype,
        )
        torch.testing.assert_close(
            our_t[t_start : t_start + ref_t.shape[0]], ref_t, atol=5e-3, rtol=5e-3
        )


@torch.inference_mode()
def test_cp_delta_rule_t_precompute_varlen_tail_is_projected(
    qkv_factory,
    seed=int(os.environ.get("SEED", "0")),
):
    _skip_if_cp_unsupported()
    _seed_all(seed)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    num_heads = 1
    head_size = 128
    seq_lens = [96]
    total_seqlen = sum(seq_lens)
    max_seqlen = max(seq_lens)
    cu_seqlens = _make_cu_seqlens(seq_lens, device)

    with torch.device(device):
        _, k, _ = qkv_factory(
            seq_lens, num_heads, num_heads, num_heads, head_size, dtype=dtype
        )
    k = torch.nn.functional.normalize(k.float(), p=2.0, dim=-1).to(dtype).contiguous()
    beta = _make_gates(total_seqlen, num_heads, 0.99, device)

    got = cp_delta_rule_t_precompute_dsl(
        k, beta, cu_seqlens, total_seqlen, max_seqlen=max_seqlen
    )
    torch.cuda.synchronize()

    tail = got[1, 0]
    torch.testing.assert_close(
        tail[32:], torch.zeros_like(tail[32:]), atol=0.0, rtol=0.0
    )
    torch.testing.assert_close(
        tail[:, 32:], torch.zeros_like(tail[:, 32:]), atol=0.0, rtol=0.0
    )


@torch.inference_mode()
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("num_heads", [1, 2])
@pytest.mark.parametrize("gate_baseline", [0.9, 0.99, 0.9995])
@pytest.mark.parametrize(
    "seq_lens, cp_chunk_len",
    [
        ([64, 192], 64),
        ([128, 200], 128),
        ([192], 192),
        ([1024, 3000], 1024),
        ([96, 64, 192], 128),
    ],
)
def test_cp_delta_rule_mn_precompute(
    qkv_factory,
    dtype,
    seq_lens,
    cp_chunk_len,
    num_heads,
    gate_baseline,
    seed=int(os.environ.get("SEED", "0")),
):
    _skip_if_cp_unsupported()
    _seed_all(seed)
    device = torch.device("cuda")
    dtype = getattr(torch, dtype)
    head_size = 128
    block_size = 64
    total_seqlen = sum(seq_lens)
    max_seqlen = max(seq_lens)
    cu_seqlens = _make_cu_seqlens(seq_lens, device)

    with torch.device(device):
        _, k, v = qkv_factory(
            seq_lens, num_heads, num_heads, num_heads, head_size, dtype=dtype
        )
    k = torch.nn.functional.normalize(k.float(), p=2.0, dim=-1).to(dtype).contiguous()
    v = v.contiguous()
    alpha = _make_gates(total_seqlen, num_heads, gate_baseline, device)
    beta = _make_gates(total_seqlen, num_heads, gate_baseline, device)

    t = cp_delta_rule_t_precompute_dsl(
        k, beta, cu_seqlens, total_seqlen, max_seqlen=max_seqlen
    )
    our_transfer, our_state = cp_delta_rule_mn_precompute_dsl(
        k,
        v,
        t,
        alpha,
        cu_seqlens,
        total_seqlen,
        cp_chunk_len=cp_chunk_len,
        max_seqlen=max_seqlen,
    )
    torch.cuda.synchronize()

    assert our_transfer.shape == (
        workspace_num_chunks_host(cu_seqlens.cpu(), cp_chunk_len, total_seqlen),
        num_heads,
        head_size,
        head_size,
    )
    assert our_state.shape == our_transfer.shape

    for seq_idx, seq_len in enumerate(seq_lens):
        seq_start = int(cu_seqlens[seq_idx].item())
        cp_start = chunk_bound_host(seq_idx, seq_start, cp_chunk_len)
        t_start = chunk_bound_host(seq_idx, seq_start, block_size)
        num_cp_chunks = (seq_len + cp_chunk_len - 1) // cp_chunk_len
        for chunk_idx in range(num_cp_chunks):
            chunk_offset = chunk_idx * cp_chunk_len
            chunk_end = min(seq_len, chunk_offset + cp_chunk_len)
            num_t_blocks = (chunk_end - chunk_offset + block_size - 1) // block_size
            t_block_offset = chunk_idx * (cp_chunk_len // block_size)
            slot = cp_start + chunk_idx
            ref_transfer, ref_state = reference.blockwise_cp_delta_rule_pre_transposed(
                k[seq_start + chunk_offset : seq_start + chunk_end],
                v[seq_start + chunk_offset : seq_start + chunk_end],
                alpha[seq_start + chunk_offset : seq_start + chunk_end],
                t[t_start + t_block_offset : t_start + t_block_offset + num_t_blocks],
                block_size=block_size,
                kv_dtype=torch.float32,
            )
            if dtype == torch.bfloat16:
                atol = 5e-3
                rtol = 2e-3
            else:
                atol = 1e-3
                rtol = 5e-4
            torch.testing.assert_close(
                our_transfer[slot].transpose(-1, -2), ref_transfer, atol=atol, rtol=rtol
            )
            torch.testing.assert_close(
                our_state[slot].transpose(-1, -2), ref_state, atol=atol, rtol=rtol
            )


@torch.inference_mode()
@pytest.mark.parametrize("kernel_kind", FIXUP_KERNEL_KINDS)
@pytest.mark.parametrize("use_initial_state", [False, True])
@pytest.mark.parametrize("num_heads", [1, 3])
@pytest.mark.parametrize(
    "seq_lens, cp_chunk_len", [([96, 0, 300], 128), ([1], 1), ([2], 1), ([5], 1)]
)
def test_cp_delta_rule_fixup(
    seq_lens,
    cp_chunk_len,
    num_heads,
    use_initial_state,
    kernel_kind,
    seed=int(os.environ.get("SEED", "0")),
):
    _skip_if_cp_unsupported()
    _seed_all(seed)
    device = torch.device("cuda")
    head_size = 128
    cu_seqlens = _make_cu_seqlens(seq_lens, device)
    total_seqlen = sum(seq_lens)
    total_cp_chunks = workspace_num_chunks_host(
        cu_seqlens.cpu(), cp_chunk_len, total_seqlen
    )

    local_transfer = (
        torch.randn(
            total_cp_chunks,
            num_heads,
            head_size,
            head_size,
            dtype=torch.float32,
            device=device,
        )
        * 0.02
    )
    local_state = (
        torch.randn(
            total_cp_chunks,
            num_heads,
            head_size,
            head_size,
            dtype=torch.float32,
            device=device,
        )
        * 0.1
    )
    diag = torch.arange(head_size, device=device)
    local_transfer[:, :, diag, diag] += 0.9
    initial_state = None
    if use_initial_state:
        initial_state = (
            torch.randn(
                len(seq_lens),
                num_heads,
                head_size,
                head_size,
                dtype=torch.float32,
                device=device,
            )
            * 0.03
        )

    our_fixed_state = cp_delta_rule_fixup_dsl(
        local_transfer.contiguous(),
        local_state.contiguous(),
        cu_seqlens,
        total_seqlen,
        cp_chunk_len=cp_chunk_len,
        initial_state=initial_state,
        _kernel_kind=kernel_kind,
    )
    torch.cuda.synchronize()

    ref_transfers_by_seq = []
    ref_states_by_seq = []
    ref_initial_states_by_seq = []
    ref_seq_indices = []
    for seq_idx, seq_len in enumerate(seq_lens):
        seq_start = int(cu_seqlens[seq_idx].item())
        chunk_start = chunk_bound_host(seq_idx, seq_start, cp_chunk_len)
        num_chunks = (seq_len + cp_chunk_len - 1) // cp_chunk_len
        seq_slots = []
        for chunk_idx in range(num_chunks):
            slot = chunk_start + chunk_idx
            seq_slots.append(slot)
        if seq_slots:
            ref_transfers_by_seq.append(local_transfer[seq_slots])
            ref_states_by_seq.append(local_state[seq_slots])
            if use_initial_state:
                ref_initial_states_by_seq.append(initial_state[seq_idx])
            ref_seq_indices.append(seq_idx)

    _, ref_by_seq = reference.cp_delta_rule_fixup_transposed(
        ref_transfers_by_seq,
        ref_states_by_seq,
        ref_initial_states_by_seq if use_initial_state else None,
    )
    for seq_idx, seq_fixed in zip(ref_seq_indices, ref_by_seq):  # noqa: B905
        seq_start = int(cu_seqlens[seq_idx].item())
        chunk_start = chunk_bound_host(seq_idx, seq_start, cp_chunk_len)
        for chunk_idx in range(seq_fixed.shape[0]):
            torch.testing.assert_close(
                our_fixed_state[chunk_start + chunk_idx],
                seq_fixed[chunk_idx],
                atol=FIXUP_TF32_ATOL,
                rtol=FIXUP_TF32_RTOL,
            )


@torch.inference_mode()
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("chunk_len", [64, 128])
@pytest.mark.parametrize("gate_baseline", [0.9, 0.9995])
@pytest.mark.parametrize("store_state", [True, False])
def test_cp_delta_rule_prefill_varlen_matches_non_cp_prefill(
    qkv_factory,
    dtype,
    chunk_len,
    gate_baseline,
    store_state,
    seed=int(os.environ.get("SEED", "0")),
):
    _skip_if_cp_unsupported()
    _seed_all(seed)
    device = torch.device("cuda")
    dtype = getattr(torch, dtype)
    num_heads = 1
    head_size = 128
    cp_chunk_len = chunk_len
    seq_lens = [chunk_len, chunk_len]
    total_seqlen = sum(seq_lens)
    max_seqlen = max(seq_lens)
    cu_values = [0]
    for seq_len in seq_lens:
        cu_values.append(cu_values[-1] + seq_len)
    cu_seqlens = torch.tensor(cu_values, dtype=torch.int64, device=device)
    scale = 1.0

    with torch.device(device):
        q, k, v = qkv_factory(
            seq_lens, num_heads, num_heads, num_heads, head_size, dtype=dtype
        )
    k = torch.nn.functional.normalize(k.float(), p=2.0, dim=-1).to(dtype).contiguous()
    q = q.contiguous()
    v = v.contiguous()
    alpha = _make_gates(total_seqlen, num_heads, gate_baseline, device)
    beta = _make_gates(total_seqlen, num_heads, gate_baseline, device)

    t = cp_delta_rule_t_precompute_dsl(
        k, beta, cu_seqlens, total_seqlen, max_seqlen=max_seqlen
    )
    local_transfer, local_state = cp_delta_rule_mn_precompute_dsl(
        k,
        v,
        t,
        alpha,
        cu_seqlens,
        total_seqlen,
        cp_chunk_len=cp_chunk_len,
        max_seqlen=max_seqlen,
    )
    fixed_state = cp_delta_rule_fixup_dsl(
        local_transfer, local_state, cu_seqlens, total_seqlen, cp_chunk_len=cp_chunk_len
    )
    fixed_before = fixed_state.clone()

    our_o = torch.empty_like(q)
    our_state = torch.empty(
        len(seq_lens),
        num_heads,
        head_size,
        head_size,
        dtype=torch.float32,
        device=device,
    )
    cp_delta_rule_prefill_dsl(
        our_o,
        our_state if store_state else None,
        q,
        k,
        v,
        t,
        fixed_state,
        alpha,
        scale,
        cu_seqlens,
        total_seqlen,
        cp_chunk_len=cp_chunk_len,
        max_seqlen=max_seqlen,
    )
    torch.cuda.synchronize()
    if not store_state:
        # No final state asked for: none lands in the fixup workspace.
        assert torch.equal(fixed_state, fixed_before)

    ref_o = torch.empty_like(q)
    ref_state = torch.empty(
        len(seq_lens),
        num_heads,
        head_size,
        head_size,
        dtype=torch.float32,
        device=device,
    )
    chunk_gated_delta_rule(
        q,
        k,
        v,
        alpha,
        beta,
        scale,
        None,
        True,
        cu_seqlens,
        use_qk_l2norm_in_kernel=False,
        output=ref_o,
        output_state=ref_state,
        use_cp=False,
    )
    torch.cuda.synchronize()

    torch.testing.assert_close(our_o, ref_o, atol=4e-2, rtol=4e-2)
    if store_state:
        torch.testing.assert_close(our_state, ref_state, atol=4e-2, rtol=4e-2)


@torch.inference_mode()
@pytest.mark.parametrize(
    "num_q_heads, num_k_heads, num_v_heads", [(4, 1, 1), (1, 1, 4)]
)
def test_cp_delta_rule_prefill_varlen_matches_non_cp_prefill_unequal_heads(
    qkv_factory,
    num_q_heads,
    num_k_heads,
    num_v_heads,
    seed=int(os.environ.get("SEED", "0")),
):
    _skip_if_cp_unsupported()
    _seed_all(seed)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    head_size = 128
    cp_chunk_len = 64
    seq_lens = [96, 64]
    total_seqlen = sum(seq_lens)
    max_seqlen = max(seq_lens)
    cu_values = [0]
    for seq_len in seq_lens:
        cu_values.append(cu_values[-1] + seq_len)
    cu_seqlens = torch.tensor(cu_values, dtype=torch.int64, device=device)
    num_sab_heads = max(num_q_heads, num_v_heads)
    scale = 1.0

    with torch.device(device):
        q, k, v = qkv_factory(
            seq_lens, num_q_heads, num_k_heads, num_v_heads, head_size, dtype=dtype
        )
    k = torch.nn.functional.normalize(k.float(), p=2.0, dim=-1).to(dtype).contiguous()
    q = q.contiguous()
    v = v.contiguous()
    alpha = _make_gates(total_seqlen, num_sab_heads, 0.99, device)
    beta = _make_gates(total_seqlen, num_sab_heads, 0.99, device)

    t = cp_delta_rule_t_precompute_dsl(
        k, beta, cu_seqlens, total_seqlen, max_seqlen=max_seqlen
    )
    local_transfer, local_state = cp_delta_rule_mn_precompute_dsl(
        k,
        v,
        t,
        alpha,
        cu_seqlens,
        total_seqlen,
        cp_chunk_len=cp_chunk_len,
        max_seqlen=max_seqlen,
    )
    fixed_state = cp_delta_rule_fixup_dsl(
        local_transfer, local_state, cu_seqlens, total_seqlen, cp_chunk_len=cp_chunk_len
    )

    our_o = torch.empty(
        total_seqlen, num_sab_heads, head_size, dtype=dtype, device=device
    )
    our_state = torch.empty(
        len(seq_lens),
        num_sab_heads,
        head_size,
        head_size,
        dtype=torch.float32,
        device=device,
    )
    cp_delta_rule_prefill_dsl(
        our_o,
        our_state,
        q,
        k,
        v,
        t,
        fixed_state,
        alpha,
        scale,
        cu_seqlens,
        total_seqlen,
        cp_chunk_len=cp_chunk_len,
        max_seqlen=max_seqlen,
    )
    torch.cuda.synchronize()

    ref_o = torch.empty_like(our_o)
    ref_state = torch.empty_like(our_state)
    chunk_gated_delta_rule(
        q,
        k,
        v,
        alpha,
        beta,
        scale,
        None,
        True,
        cu_seqlens,
        use_qk_l2norm_in_kernel=False,
        output=ref_o,
        output_state=ref_state,
        use_cp=False,
    )
    torch.cuda.synchronize()

    torch.testing.assert_close(our_o, ref_o, atol=4e-2, rtol=4e-2)
    torch.testing.assert_close(our_state, ref_state, atol=4e-2, rtol=4e-2)


@torch.inference_mode()
@pytest.mark.parametrize(
    "dtype, seq_lens, cp_chunk_len, num_q_heads, num_k_heads, num_v_heads, gate_baseline, scale",
    [
        (torch.bfloat16, [2048], 1024, 1, 1, 1, 0.99, 1.0),
        (torch.bfloat16, [4096], 2048, 2, 1, 1, 0.9995, 1.0),
        (torch.float16, [2049], 1024, 1, 1, 1, 0.99, "auto"),
        (torch.float16, [8193], 2048, 1, 1, 1, 0.99, "auto"),
        (torch.bfloat16, [1536, 257], 1024, 1, 1, 2, 0.99, 1.0),
    ],
)
def test_cp_delta_rule_kernel_chain_long_small_bh_matches_non_cp_prefill(
    qkv_factory,
    dtype,
    seq_lens,
    cp_chunk_len,
    num_q_heads,
    num_k_heads,
    num_v_heads,
    gate_baseline,
    scale,
    seed=int(os.environ.get("SEED", "0")),
):
    _skip_if_cp_unsupported()
    _seed_all(seed)
    device = torch.device("cuda")
    head_size = 128
    total_seqlen = sum(seq_lens)
    max_seqlen = max(seq_lens)
    num_sab_heads = max(num_q_heads, num_v_heads)
    cu_seqlens = _make_cu_seqlens(seq_lens, device)
    scale = 1.0 / math.sqrt(head_size) if scale == "auto" else scale

    with torch.device(device):
        q, k, v = qkv_factory(
            seq_lens, num_q_heads, num_k_heads, num_v_heads, head_size, dtype=dtype
        )
    q = q.contiguous()
    k = torch.nn.functional.normalize(k.float(), p=2.0, dim=-1).to(dtype).contiguous()
    v = v.contiguous()
    alpha = _make_gates(total_seqlen, num_sab_heads, gate_baseline, device)
    beta = _make_gates(total_seqlen, num_sab_heads, gate_baseline, device)

    our_o, our_state = _run_cp_kernel_chain(
        q, k, v, alpha, beta, cu_seqlens, total_seqlen, max_seqlen, cp_chunk_len, scale
    )
    torch.cuda.synchronize()
    ref_o, ref_state = _run_non_cp_prefill(q, k, v, alpha, beta, cu_seqlens, scale)
    torch.cuda.synchronize()

    torch.testing.assert_close(our_o, ref_o, atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(our_state, ref_state, atol=5e-2, rtol=5e-2)


@torch.inference_mode()
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("seq_lens", [[192, 64], [1025]])
def test_cp_delta_rule_e2e_with_initial_state(
    qkv_factory,
    dtype,
    seq_lens,
    seed=int(os.environ.get("SEED", "0")),
):
    _skip_if_cp_unsupported()
    _seed_all(seed)
    device = torch.device("cuda")
    head_size = 128
    total_seqlen = sum(seq_lens)
    cu_seqlens = _make_cu_seqlens(seq_lens, device)
    scale = 1.0
    dtype = getattr(torch, dtype)
    num_heads = 1

    with torch.device(device):
        q, k, v = qkv_factory(
            seq_lens, num_heads, num_heads, num_heads, head_size, dtype=dtype
        )
    q = q.contiguous()
    k = torch.nn.functional.normalize(k.float(), p=2.0, dim=-1).to(dtype).contiguous()
    v = v.contiguous()
    alpha = _make_gates(total_seqlen, num_heads, 0.99, device)
    beta = _make_gates(total_seqlen, num_heads, 0.99, device)
    initial_state = (
        torch.randn(
            len(seq_lens),
            num_heads,
            head_size,
            head_size,
            dtype=torch.float32,
            device=device,
        )
        * 0.02
    )

    our_o = torch.empty(
        [total_seqlen, num_heads, head_size], dtype=q.dtype, device=q.device
    )
    our_state = torch.empty_like(initial_state)
    cp_delta_rule_dsl(
        our_o,
        our_state,
        q,
        k,
        v,
        alpha,
        beta,
        cu_seqlens,
        scale,
        initial_state=initial_state,
        max_seqlen=max(seq_lens),
        cp_chunk_len=128,
    )
    torch.cuda.synchronize()

    ref_o, ref_state = _run_non_cp_prefill(
        q, k, v, alpha, beta, cu_seqlens, scale, initial_state=initial_state
    )
    torch.cuda.synchronize()

    torch.testing.assert_close(our_o, ref_o, atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(our_state, ref_state, atol=5e-2, rtol=5e-2)


@pytest.mark.parametrize("gate_baseline", [0.9995, 0.99])
@pytest.mark.parametrize("num_heads", [(1, 1, 1), (2, 2, 8), (4, 1, 1), (16, 16, 64)])
@pytest.mark.parametrize("seq_lens", [[192, 64], [2048], [1025], [9999, 65530]])
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@torch.inference_mode()
def test_cp_delta_rule_e2e(
    qkv_factory,
    dtype,
    seq_lens,
    num_heads,
    gate_baseline,
    seed=int(os.environ.get("SEED", "0")),
):
    _skip_if_cp_unsupported()
    _seed_all(seed)
    device = torch.device("cuda")
    head_size = 128
    total_seqlen = sum(seq_lens)
    cu_seqlens = _make_cu_seqlens(seq_lens, device)
    scale = 1.0
    dtype = getattr(torch, dtype)

    num_q_heads, num_k_heads, num_v_heads = num_heads
    num_o_heads = max(num_q_heads, num_v_heads)
    num_sab_heads = max(num_heads)

    with torch.device(device):
        q, k, v = qkv_factory(
            seq_lens, num_q_heads, num_k_heads, num_v_heads, head_size, dtype=dtype
        )
    q = q.contiguous()
    k = torch.nn.functional.normalize(k.float(), p=2.0, dim=-1).to(dtype).contiguous()
    v = v.contiguous()
    alpha = _make_gates(total_seqlen, num_sab_heads, gate_baseline, device)
    beta = _make_gates(total_seqlen, num_sab_heads, gate_baseline, device)

    our_o = torch.empty(
        [total_seqlen, num_o_heads, head_size], dtype=q.dtype, device=q.device
    )
    our_state = torch.empty(
        len(seq_lens),
        num_sab_heads,
        head_size,
        head_size,
        dtype=torch.float32,
        device=device,
    )
    our_o.fill_(float("nan"))
    our_state.fill_(float("nan"))
    cp_delta_rule_dsl(
        our_o,
        our_state,
        q,
        k,
        v,
        alpha,
        beta,
        cu_seqlens,
        scale,
        max_seqlen=max(seq_lens),
    )
    torch.cuda.synchronize()

    ref_o = torch.empty_like(our_o)
    ref_state = torch.empty_like(our_state)
    chunk_gated_delta_rule(
        q,
        k,
        v,
        alpha,
        beta,
        scale,
        None,
        True,
        cu_seqlens,
        use_qk_l2norm_in_kernel=False,
        output=ref_o,
        output_state=ref_state,
        use_cp=False,
    )
    torch.cuda.synchronize()

    if dtype == torch.bfloat16:
        ref_o = ref_o.to(dtype)
        atol_o = 2e-2
        rtol_o = 2e-2
        atol_state = 1e-2
        rtol_state = 5e-3
    else:
        atol_o = 5e-3
        rtol_o = 5e-3
        atol_state = 1e-3
        rtol_state = 1e-3

    torch.testing.assert_close(our_o, ref_o, atol=atol_o, rtol=rtol_o)
    torch.testing.assert_close(our_state, ref_state, atol=atol_state, rtol=rtol_state)


@torch.inference_mode()
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("seq_lens", [[128], [256, 64], [2048], [64, 2048, 128]])
@pytest.mark.parametrize("pass_max_seqlen", [True, False])
def test_cp_delta_rule_public_wrapper_matches_non_cp_prefill(
    qkv_factory,
    dtype,
    seq_lens,
    pass_max_seqlen,
    seed=int(os.environ.get("SEED", "0")),
):
    _skip_if_cp_unsupported()
    _seed_all(seed)
    device = torch.device("cuda")
    dtype = getattr(torch, dtype)
    head_size = 128
    num_heads = 1
    total_seqlen = sum(seq_lens)
    cu_seqlens = _make_cu_seqlens(seq_lens, device)
    scale = 1.0

    with torch.device(device):
        q, k, v = qkv_factory(
            seq_lens, num_heads, num_heads, num_heads, head_size, dtype=dtype
        )
    q = q.contiguous()
    k = torch.nn.functional.normalize(k.float(), p=2.0, dim=-1).to(dtype).contiguous()
    v = v.contiguous()
    alpha = _make_gates(total_seqlen, num_heads, 0.99, device)
    beta = _make_gates(total_seqlen, num_heads, 0.99, device)

    our_o, our_state = chunk_gated_delta_rule(
        q,
        k,
        v,
        alpha,
        beta,
        scale,
        None,
        True,
        cu_seqlens,
        use_qk_l2norm_in_kernel=False,
        use_cp=True,
        max_seqlen=max(seq_lens) if pass_max_seqlen else None,
    )
    ref_o, ref_state = chunk_gated_delta_rule(
        q,
        k,
        v,
        alpha,
        beta,
        scale,
        None,
        True,
        cu_seqlens,
        use_qk_l2norm_in_kernel=False,
        use_cp=False,
    )
    torch.cuda.synchronize()

    torch.testing.assert_close(our_o, ref_o, atol=4e-2, rtol=4e-2)
    torch.testing.assert_close(our_state, ref_state, atol=4e-2, rtol=4e-2)


@torch.inference_mode()
@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("seq_lens", [[128], [256, 64]])
def test_cp_delta_rule_external_state_dtype(
    qkv_factory,
    state_dtype,
    seq_lens,
    seed=int(os.environ.get("SEED", "0")),
):
    _skip_if_cp_unsupported()
    device = torch.device("cuda")
    _seed_all(seed)
    dtype = torch.bfloat16
    head_size = 128
    num_heads = 1
    num_seqs = len(seq_lens)
    total_seqlen = sum(seq_lens)
    cu_seqlens = _make_cu_seqlens(seq_lens, device)

    with device:
        q, k, v = qkv_factory(
            seq_lens, num_heads, num_heads, num_heads, head_size, dtype=dtype
        )
        initial_state = (
            torch.randn(num_seqs, num_heads, head_size, head_size) * 0.01
        ).to(state_dtype)
    q = q.contiguous()
    k = torch.nn.functional.normalize(k.float(), p=2.0, dim=-1).to(dtype).contiguous()
    v = v.contiguous()
    alpha = _make_gates(total_seqlen, num_heads, 0.99, device)
    beta = _make_gates(total_seqlen, num_heads, 0.99, device)
    our_o = torch.empty_like(q)
    ref_o = torch.empty_like(q)
    our_state = torch.empty_like(initial_state)
    ref_state = torch.empty_like(initial_state)

    chunk_gated_delta_rule(
        q,
        k,
        v,
        alpha,
        beta,
        1.0,
        initial_state,
        True,
        cu_seqlens,
        False,
        output=our_o,
        output_state=our_state,
        use_cp=True,
        max_seqlen=max(seq_lens),
    )
    chunk_gated_delta_rule(
        q,
        k,
        v,
        alpha,
        beta,
        1.0,
        initial_state,
        True,
        cu_seqlens,
        False,
        output=ref_o,
        output_state=ref_state,
        use_cp=False,
    )
    torch.cuda.synchronize()

    torch.testing.assert_close(our_o, ref_o, atol=4e-2, rtol=4e-2)
    torch.testing.assert_close(our_state, ref_state, atol=4e-2, rtol=4e-2)


@torch.inference_mode()
def test_cp_delta_rule_refuses_non_1d_cu_seqlens_with_warm_plan():
    """A cached plan must not let a non-1D cu_seqlens bypass rank validation."""
    _skip_if_cp_unsupported()
    device = torch.device("cuda")
    seq_len = 128
    q = torch.zeros(seq_len, 1, 128, dtype=torch.bfloat16, device=device)
    k = torch.zeros_like(q)
    v = torch.zeros_like(q)
    o = torch.empty_like(q)
    state = torch.empty(1, 1, 128, 128, dtype=torch.float32, device=device)
    alpha = torch.ones(seq_len, 1, dtype=torch.float32, device=device)
    beta = torch.ones(seq_len, 1, dtype=torch.float32, device=device)
    cu_seqlens = _make_cu_seqlens([seq_len], device)

    cp_delta_rule_dsl(o, state, q, k, v, alpha, beta, cu_seqlens, 1.0)
    torch.cuda.synchronize()

    for bad_cu_seqlens in (
        torch.tensor(
            [[0, 0], [seq_len, seq_len]], dtype=cu_seqlens.dtype, device=device
        ),
        torch.tensor(0, dtype=cu_seqlens.dtype, device=device),
    ):
        with pytest.raises(RuntimeError, match="cu_seqlens must be 1D"):
            cp_delta_rule_dsl(o, state, q, k, v, alpha, beta, bad_cu_seqlens, 1.0)


@torch.inference_mode()
def test_cp_delta_rule_warm_plan_reuse_and_state_layout_key(qkv_factory):
    """A cached plan must serve back-to-back calls with the same key but fresh
    caller tensors and different cu_seqlens values, and must take a new plan
    when the state pool layout or alignment changes."""
    _skip_if_cp_unsupported()
    _seed_all(0)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    head_size = 128
    num_heads = 1
    cp_chunk_len = 128
    plans = sys.modules[cp_delta_rule_dsl.__module__]._cp_plans
    clear_cp_plans()

    def _make_inputs(seq_lens):
        total_seqlen = sum(seq_lens)
        with torch.device(device):
            q, k, v = qkv_factory(
                seq_lens, num_heads, num_heads, num_heads, head_size, dtype=dtype
            )
        q = q.contiguous()
        k = (
            torch.nn.functional.normalize(k.float(), p=2.0, dim=-1)
            .to(dtype)
            .contiguous()
        )
        v = v.contiguous()
        alpha = _make_gates(total_seqlen, num_heads, 0.99, device)
        beta = _make_gates(total_seqlen, num_heads, 0.99, device)
        cu_seqlens = _make_cu_seqlens(seq_lens, device)
        initial_state = (
            torch.randn(
                len(seq_lens),
                num_heads,
                head_size,
                head_size,
                dtype=torch.float32,
                device=device,
            )
            * 0.02
        )
        return q, k, v, alpha, beta, cu_seqlens, initial_state

    try:
        assert len(plans) == 0

        # Call 1 and Call 2 share the same cp_plan_key (identical shapes, dtypes,
        # max_seqlen, cp_chunk_len, cu_seqlens length, and state layout), but use
        # fresh buffers, swapped sequence lengths, and different scales.
        q1, k1, v1, alpha1, beta1, cu1, init1 = _make_inputs([192, 64])
        o1 = torch.full_like(q1, float("nan"))
        state1 = torch.full_like(init1, float("nan"))
        cp_delta_rule_dsl(
            o1,
            state1,
            q1,
            k1,
            v1,
            alpha1,
            beta1,
            cu1,
            1.0,
            initial_state=init1,
            max_seqlen=192,
            cp_chunk_len=cp_chunk_len,
        )
        torch.cuda.synchronize()

        assert len(plans) == 1
        first_plan = next(iter(plans.values()))
        o1_snapshot = o1.clone()
        state1_snapshot = state1.clone()

        q2, k2, v2, alpha2, beta2, cu2, init2 = _make_inputs([64, 192])
        o2 = torch.full_like(q2, float("nan"))
        state2 = torch.full_like(init2, float("nan"))
        cp_delta_rule_dsl(
            o2,
            state2,
            q2,
            k2,
            v2,
            alpha2,
            beta2,
            cu2,
            0.5,
            initial_state=init2,
            max_seqlen=192,
            cp_chunk_len=cp_chunk_len,
        )
        torch.cuda.synchronize()

        assert len(plans) == 1
        assert next(iter(plans.values())) is first_plan
        assert torch.equal(o1, o1_snapshot)
        assert torch.equal(state1, state1_snapshot)
        assert not torch.equal(o1, o2)
        assert not torch.equal(state1, state2)

        ref_o1, ref_state1 = _run_non_cp_prefill(
            q1, k1, v1, alpha1, beta1, cu1, 1.0, initial_state=init1
        )
        ref_o2, ref_state2 = _run_non_cp_prefill(
            q2, k2, v2, alpha2, beta2, cu2, 0.5, initial_state=init2
        )
        torch.cuda.synchronize()

        torch.testing.assert_close(o1, ref_o1, atol=5e-2, rtol=5e-2)
        torch.testing.assert_close(state1, ref_state1, atol=5e-2, rtol=5e-2)
        torch.testing.assert_close(o2, ref_o2, atol=5e-2, rtol=5e-2)
        torch.testing.assert_close(state2, ref_state2, atol=5e-2, rtol=5e-2)

        # Indexed state pools: a contiguous pool and a strided pool (both padded
        # outer stride and non-unit inner stride) must take distinct plans.
        n_pool = 5
        slots = [3, 1]
        untouched = [i for i in range(n_pool) if i not in slots]
        state_indices = torch.tensor(slots, dtype=torch.int32, device=device)

        compact_init = torch.zeros(
            n_pool, num_heads, head_size, head_size, dtype=torch.float32, device=device
        )
        for i, slot in enumerate(slots):
            compact_init[slot] = init1[i]
        compact_state = torch.full_like(compact_init, float("nan"))
        o_compact = torch.full_like(q1, float("nan"))
        cp_delta_rule_dsl(
            o_compact,
            compact_state,
            q1,
            k1,
            v1,
            alpha1,
            beta1,
            cu1,
            1.0,
            initial_state=compact_init,
            state_indices=state_indices,
            max_seqlen=192,
            cp_chunk_len=cp_chunk_len,
        )
        torch.cuda.synchronize()

        assert len(plans) == 2
        compact_plan = list(plans.values())[-1]
        compact_state_snapshot = compact_state[slots].clone()
        torch.testing.assert_close(o_compact, ref_o1, atol=5e-2, rtol=5e-2)
        torch.testing.assert_close(
            compact_state[slots], ref_state1, atol=5e-2, rtol=5e-2
        )
        assert torch.isnan(compact_state[untouched]).all()

        inner_stride = 2
        slot_stride = num_heads * head_size * head_size * inner_stride + 96
        strided_shape = (n_pool, num_heads, head_size, head_size)
        strided_strides = (
            slot_stride,
            head_size * head_size * inner_stride,
            head_size * inner_stride,
            inner_stride,
        )
        strided_init = torch.zeros(
            n_pool * slot_stride, dtype=torch.float32, device=device
        ).as_strided(strided_shape, strided_strides)
        for i, slot in enumerate(slots):
            strided_init[slot] = init1[i]
        strided_state = torch.full(
            (n_pool * slot_stride,), float("nan"), dtype=torch.float32, device=device
        ).as_strided(strided_shape, strided_strides)
        assert not strided_init.is_contiguous() and not strided_state.is_contiguous()
        o_strided = torch.full_like(q1, float("nan"))
        cp_delta_rule_dsl(
            o_strided,
            strided_state,
            q1,
            k1,
            v1,
            alpha1,
            beta1,
            cu1,
            1.0,
            initial_state=strided_init,
            state_indices=state_indices,
            max_seqlen=192,
            cp_chunk_len=cp_chunk_len,
        )
        torch.cuda.synchronize()

        assert len(plans) == 3
        assert list(plans.values())[-1] is not compact_plan
        assert torch.equal(compact_state[slots], compact_state_snapshot)
        torch.testing.assert_close(o_strided, ref_o1, atol=5e-2, rtol=5e-2)
        torch.testing.assert_close(
            strided_state[slots], ref_state1, atol=5e-2, rtol=5e-2
        )
        assert torch.isnan(strided_state[untouched]).all()

        # A state pool shifted 4 bytes off a 16-byte boundary must produce a
        # distinct plan key and be rejected rather than reusing the aligned plan.
        shifted_state = torch.empty(
            compact_state.numel() + 1, dtype=torch.float32, device=device
        )[1:].view_as(compact_state)
        assert shifted_state.is_contiguous() and shifted_state.data_ptr() % 16 == 4
        aligned_key = cp_plan_key(
            q1.device,
            q1,
            k1,
            v1,
            cu1,
            compact_init,
            compact_state,
            state_indices,
            None,
            None,
            0,
            192,
            cp_chunk_len,
            CP_CHUNK_LEN_GRANULARITY,
        )
        shifted_key = cp_plan_key(
            q1.device,
            q1,
            k1,
            v1,
            cu1,
            compact_init,
            shifted_state,
            state_indices,
            None,
            None,
            0,
            192,
            cp_chunk_len,
            CP_CHUNK_LEN_GRANULARITY,
        )
        assert aligned_key in plans
        assert shifted_key != aligned_key
        assert shifted_key not in plans
        with pytest.raises((RuntimeError, ValueError)):
            cp_delta_rule_dsl(
                o_compact,
                shifted_state,
                q1,
                k1,
                v1,
                alpha1,
                beta1,
                cu1,
                1.0,
                initial_state=compact_init,
                state_indices=state_indices,
                max_seqlen=192,
                cp_chunk_len=cp_chunk_len,
            )
    finally:
        clear_cp_plans()


@torch.inference_mode()
def test_cp_delta_rule_public_wrapper_refuses_a_misaligned_gate():
    """A contiguous gate off its 16-byte boundary is refused."""
    device = torch.device("cuda")
    if get_compute_capability(device)[0] != 8:
        pytest.skip("the SM8x CP stages check their pointer alignment")
    seq_len = 128
    x = torch.zeros(seq_len, 1, 128, dtype=torch.bfloat16, device=device)
    alpha = torch.ones(seq_len, 1, dtype=torch.float32, device=device)
    beta = torch.ones(seq_len + 1, dtype=torch.float32, device=device)[1:].view(
        seq_len, 1
    )
    assert beta.is_contiguous() and beta.data_ptr() % 16
    with pytest.raises(RuntimeError, match="16-byte alignment for beta"):
        chunk_gated_delta_rule(
            x,
            x,
            x,
            alpha,
            beta,
            1.0,
            None,
            True,
            _make_cu_seqlens([seq_len], device),
            use_qk_l2norm_in_kernel=False,
            use_cp=True,
        )


@torch.inference_mode()
@pytest.mark.parametrize(
    "seq_lens, enters_cp_without_host_copy",
    [
        ([8192], True),
        ([8191], False),
        ([8192, 8192], True),
        ([20000, 4000], True),
        # The longest sequence is 9000 tokens but ceil(9100 / 2) is 4550, so the
        # rule without a host copy keeps the fused route.
        ([9000, 100], False),
    ],
)
def test_sm80_auto_cp_without_host_copy(
    qkv_factory, monkeypatch, seq_lens, enters_cp_without_host_copy
):
    """On compute capability 8.0, `use_cp="auto"` enters CP without `cu_seqlens_cpu`
    exactly when ceil(total / num_seqs) reaches 8192 tokens, never for a batch
    whose longest sequence is shorter, and it matches the run with the host copy."""
    device = torch.device("cuda")
    if get_compute_capability(device) != (8, 0):
        pytest.skip("the SM8x auto CP rule applies on compute capability 8.0 only")
    from flashinfer import gdn_prefill

    cp_kernel = gdn_prefill.cp_delta_rule_dsl_sm80
    cp_calls = []
    monkeypatch.setattr(
        gdn_prefill,
        "cp_delta_rule_dsl_sm80",
        lambda *args, **kwargs: cp_calls.append(1) or cp_kernel(*args, **kwargs),
    )
    _seed_all(0)
    head_size = 128
    num_heads = 1
    total_seqlen = sum(seq_lens)
    cu_seqlens = _make_cu_seqlens(seq_lens, device)
    with device:
        q, k, v = qkv_factory(
            seq_lens, num_heads, num_heads, num_heads, head_size, torch.bfloat16
        )
    k = torch.nn.functional.normalize(k.float(), p=2.0, dim=-1).to(torch.bfloat16)
    alpha = _make_gates(total_seqlen, num_heads, 0.99, device)
    beta = _make_gates(total_seqlen, num_heads, 0.99, device)

    def run(**kwargs):
        cp_calls.clear()
        out = chunk_gated_delta_rule(
            q,
            k,
            v,
            alpha,
            beta,
            1.0,
            None,
            True,
            cu_seqlens,
            use_qk_l2norm_in_kernel=False,
            **kwargs,
        )
        torch.cuda.synchronize()
        return bool(cp_calls), out

    without_copy_cp, (without_copy_o, without_copy_state) = run(use_cp="auto")
    with_copy_cp, (with_copy_o, with_copy_state) = run(
        use_cp="auto", cu_seqlens_cpu=cu_seqlens.tolist()
    )
    _, (fused_o, fused_state) = run(use_cp=False)

    assert without_copy_cp is enters_cp_without_host_copy
    # The longest sequence is at least 8192 tokens for every case but [8191].
    assert with_copy_cp is (max(seq_lens) >= 8192)
    if without_copy_cp == with_copy_cp:
        assert torch.equal(without_copy_o, with_copy_o)
        assert torch.equal(without_copy_state, with_copy_state)
    torch.testing.assert_close(without_copy_o, fused_o, atol=4e-2, rtol=4e-2)
    torch.testing.assert_close(without_copy_state, fused_state, atol=4e-2, rtol=4e-2)


@pytest.mark.parametrize("store_flag", ["store_final_state", "store_initial_state"])
def test_sm120_fixup_rejects_skip_last_with_state_store(store_flag):
    from flashinfer.gdn_kernels.delta_rule_dsl.delta_rule_cp_sm120 import (
        CPDeltaRuleFixupHmmaSm120,
        CPDeltaRuleFixupSimtSm120,
    )

    for fixup in (CPDeltaRuleFixupHmmaSm120, CPDeltaRuleFixupSimtSm120):
        with pytest.raises(ValueError, match="skip_last"):
            fixup(skip_last=True, **{store_flag: True})
        # SM100 uses these constructors with state stores and the default mode.
        assert not fixup(**{store_flag: True}).skip_last


@pytest.mark.parametrize("has_initial", [False, True])
@pytest.mark.parametrize("checkpoint_every_n_tokens", [0, 512])
@pytest.mark.parametrize(
    "cu, heads",
    [
        ([0, 4096], 1),
        ([0, 5000], 9),
        ([0, 8192], 9),
        ([0, 12288], 17),
        ([0, 16384], 1),
        ([0, 2048, 6144, 14336], 1),
        ([0, 9000, 9000, 22000], 17),
    ],
)
@torch.inference_mode()
def test_cp_skip_last_summary(
    monkeypatch, qkv_factory, cu, heads, has_initial, checkpoint_every_n_tokens
):
    """Verify skipping last-partition M/N summaries is bitwise identical on SM8x/SM90/SM12x."""
    device = torch.device("cuda")
    if cp_delta_rule_dsl is None or get_compute_capability(device)[0] not in (8, 9, 12):
        pytest.skip("requires SM8x, SM90, or SM12x CP")
    native = sys.modules[cp_delta_rule_dsl.__module__]

    chunk = 4096
    lengths = [end - start for start, end in zip(cu[:-1], cu[1:], strict=True)]
    with torch.device(device):
        q, k, v = qkv_factory(lengths, heads, heads, heads, 128, dtype=torch.bfloat16)
        k = torch.nn.functional.normalize(k.float(), dim=-1).to(q.dtype)
        alpha = torch.full((cu[-1], heads), 0.9999, dtype=torch.float32)
        beta = torch.full_like(alpha, 0.5)
        state_shape = (len(lengths), heads, 128, 128)
        initial = torch.randn(state_shape, dtype=torch.float32) if has_initial else None
        offsets = torch.tensor(cu, dtype=torch.int64)

    workspaces = {}
    get_workspace = native._get_cache_buf_view

    def poisoned(name, *args, **kwargs):
        buf = get_workspace(name, *args, **kwargs)
        if name.endswith(("_local_transfer", "_local_state", "_fixed_state")):
            workspaces[name] = buf.fill_(float("nan"))
        return buf

    monkeypatch.setattr(native, "_get_cache_buf_view", poisoned)
    last_rows = [
        chunk_bound_host(seq, cu[seq], chunk) + (length - 1) // chunk
        for seq, length in enumerate(lengths)
        if length > 0
    ]

    def run(skip_last: bool):
        workspaces.clear()
        # Empty sequences leave their output row untouched.
        state = alpha.new_zeros(state_shape)
        checkpoints = checkpoint_cu_starts = None
        if checkpoint_every_n_tokens:
            counts = [length // checkpoint_every_n_tokens for length in lengths]
            checkpoint_cu_starts = _make_cu_seqlens(counts, device)
            checkpoints = state.new_full((sum(counts), heads, 128, 128), float("nan"))
        with monkeypatch.context() as mp:
            # A warm plan bypasses both workspace allocation and kernel selection.
            mp.setattr(native, "_cp_plans", {})
            if not skip_last:
                mn_fn = native._get_mn_precompute_kernel
                fx_fn = native._get_fixup_kernel
                mp.setattr(
                    native,
                    "_get_mn_precompute_kernel",
                    lambda *a, **kw: mn_fn(*a, **{**kw, "skip_last": False}),
                )
                mp.setattr(
                    native,
                    "_get_fixup_kernel",
                    lambda *a, **kw: fx_fn(*a, **{**kw, "skip_last": False}),
                )
            result = chunk_gated_delta_rule(
                q,
                k,
                v,
                alpha,
                beta,
                initial_state=initial,
                output_final_state=True,
                output_state=state,
                cu_seqlens=offsets,
                state_checkpoints=checkpoints,
                checkpoint_cu_starts=checkpoint_cu_starts,
                checkpoint_every_n_tokens=checkpoint_every_n_tokens,
                use_cp=True,
                backend="flashinfer",
                _cp_chunk_len=chunk,
                max_seqlen=max(lengths),
            )
        assert len(workspaces) == 3
        for buf in workspaces.values():
            rows = buf[last_rows]
            assert torch.isnan(rows).all() if skip_last else torch.isfinite(rows).all()
        return result if checkpoints is None else (*result, checkpoints)

    baseline = run(False)
    for actual, expected in zip(run(True), baseline, strict=True):
        assert torch.isfinite(expected).all()
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
