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

from __future__ import annotations

import math

import pytest
import torch

import flashinfer
from flashinfer.mla import SparseMLASm120Wrapper, TieredSparseMLASm120Wrapper
from flashinfer.utils import is_sm12x_supported

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_sm12x_supported(torch.device("cuda")),
    reason="TieredSparseMLASm120Wrapper requires SM120/SM121.",
)

_LN2 = math.log(2.0)


def _make_inline_kv_rows(
    num_rows: int, family: str, device: torch.device
) -> torch.Tensor:
    if family == "dsv3_2":
        row_bytes = 656
        kv = torch.zeros((num_rows, 1, row_bytes), dtype=torch.uint8, device=device)
        if num_rows == 0:
            return kv
        fp8 = (torch.randn((num_rows, 1, 512), device=device) * 0.4).to(
            torch.float8_e4m3fn
        )
        kv[:, :, :512] = fp8.view(torch.uint8)
        scales = torch.ones((num_rows, 1, 4), dtype=torch.float32, device=device)
        kv[:, :, 512:528] = scales.view(torch.uint8)
        rope = torch.randn((num_rows, 1, 64), dtype=torch.bfloat16, device=device) * 0.2
        kv[:, :, 528:656] = rope.view(torch.uint8)
        return kv
    if family == "dsv4_1_inline":
        row_bytes = 528
        kv = torch.zeros((num_rows, 1, row_bytes), dtype=torch.uint8, device=device)
        if num_rows == 0:
            return kv
        fp8 = (torch.randn((num_rows, 1, 512), device=device) * 0.4).to(
            torch.float8_e4m3fn
        )
        kv[:, :, :512] = fp8.view(torch.uint8)
        kv[:, :, 512:528] = 127  # 2^(127-127) = 1.0
        return kv
    raise ValueError(f"Unknown family {family}")


@pytest.mark.parametrize(
    ("family", "d_qk", "kv_scale_format"),
    [
        ("dsv3_2", 576, "pow2_fp32"),
        ("dsv4_1_inline", 512, "ue8m0_g32_inline"),
    ],
)
@pytest.mark.parametrize("miss_ratio", [0.0, 0.125, 0.5, 1.0])
@pytest.mark.parametrize("use_sink", [False, True])
def test_tiered_sparse_mla_numerical_equivalence(
    family: str,
    d_qk: int,
    kv_scale_format: str,
    miss_ratio: float,
    use_sink: bool,
) -> None:
    torch.manual_seed(42)
    dev = torch.device("cuda:0")
    T, H, K = 6, 64, 512
    n_hbm, n_host = 1024, 1536

    full_hbm_kv = _make_inline_kv_rows(n_hbm + n_host, family, dev)
    hbm_kv = full_hbm_kv[:n_hbm].contiguous()
    host_kv = full_hbm_kv[n_hbm:].cpu().pin_memory()

    q = torch.randn((T, H, d_qk), dtype=torch.bfloat16, device=dev) * 0.2
    sink = torch.randn((H,), dtype=torch.float32, device=dev) if use_sink else None

    num_miss = int(round(K * miss_ratio))
    num_hit = K - num_miss
    indices = torch.empty((T, K), dtype=torch.int32, device=dev)
    for t in range(T):
        perm = torch.randperm(K, device=dev)
        row = torch.empty((K,), dtype=torch.int32, device=dev)
        if num_hit > 0:
            row[:num_hit] = torch.randint(
                0, n_hbm, (num_hit,), dtype=torch.int32, device=dev
            )
        if num_miss > 0:
            row[num_hit:] = torch.randint(
                n_hbm, n_hbm + n_host, (num_miss,), dtype=torch.int32, device=dev
            )
        indices[t] = row[perm]

    # Exercise variable topk_length including a 0-length token
    topk_length = torch.tensor(
        [0, 128, 256, 384, 500, 512], dtype=torch.int32, device=dev
    )

    ref_runner = SparseMLASm120Wrapper(
        max_num_tokens=T,
        max_num_heads=H,
        d_v=512,
        kv_scale_format=kv_scale_format,
        device=dev,
    )
    tiered_runner = TieredSparseMLASm120Wrapper(
        max_num_tokens=T,
        max_num_heads=H,
        max_topk=K,
        d_v=512,
        kv_scale_format=kv_scale_format,
        device=dev,
    )

    out_ref = torch.empty((T, H, 512), dtype=torch.bfloat16, device=dev)
    lse_ref = torch.empty((T, H), dtype=torch.float32, device=dev)
    ref_runner.run(
        q,
        full_hbm_kv,
        indices,
        out_ref,
        sm_scale=d_qk**-0.5,
        topk_length=topk_length,
        attn_sink=sink,
        out_lse=lse_ref,
    )

    out_tiered = torch.empty_like(out_ref)
    lse_tiered = tiered_runner.run(
        q,
        hbm_kv,
        host_kv,
        indices,
        out_tiered,
        sm_scale=d_qk**-0.5,
        topk_length=topk_length,
        attn_sink=sink,
        return_lse=True,
        return_lse_base="base2",
    )
    assert lse_tiered is not None

    _, overflow = tiered_runner.last_partition_stats()
    assert overflow == 0

    torch.testing.assert_close(out_tiered, out_ref, atol=1e-2, rtol=1e-2)
    finite_mask = torch.isfinite(lse_ref)
    assert torch.equal(torch.isneginf(lse_tiered), torch.isneginf(lse_ref))
    if finite_mask.any():
        torch.testing.assert_close(
            lse_tiered[finite_mask], lse_ref[finite_mask], atol=1e-3, rtol=1e-3
        )

    # Also verify return_lse_base="basee" scales finite LSEs by ln(2)
    lse_basee = tiered_runner.run(
        q,
        hbm_kv,
        host_kv,
        indices,
        out_tiered,
        sm_scale=d_qk**-0.5,
        topk_length=topk_length,
        attn_sink=sink,
        return_lse=True,
        return_lse_base="basee",
    )
    assert lse_basee is not None
    if finite_mask.any():
        torch.testing.assert_close(
            lse_basee[finite_mask], lse_ref[finite_mask] * _LN2, atol=1e-3, rtol=1e-3
        )


def test_mtp_deduplication_and_slot_map_translation() -> None:
    torch.manual_seed(7)
    dev = torch.device("cuda:0")
    T, H, K = 8, 32, 512
    n_hbm, n_host = 512, 1024
    n_logical = 4096

    full_hbm_kv = _make_inline_kv_rows(n_hbm + n_host, "dsv4_1_inline", dev)
    hbm_kv = full_hbm_kv[:n_hbm].contiguous()
    host_kv = full_hbm_kv[n_hbm:].cpu().pin_memory()

    # Build a virtual->physical slot_map where all 8 MTP tokens share the same
    # 24 cold host rows (8 * 24 = 192 miss refs -> deduplicates to 24 unique!)
    perm_phys = torch.randperm(n_hbm + n_host, dtype=torch.int32, device=dev)
    slot_map = torch.full((n_logical,), -1, dtype=torch.int32, device=dev)
    active_logical = torch.randperm(n_logical, device=dev)[: n_hbm + n_host]
    slot_map[active_logical] = perm_phys

    hot_logical = active_logical[perm_phys < n_hbm]
    cold_logical = active_logical[perm_phys >= n_hbm][:24]

    logical_indices = torch.empty((T, K), dtype=torch.int32, device=dev)
    phys_indices_ref = torch.empty((T, K), dtype=torch.int32, device=dev)
    for t in range(T):
        chosen_hot = hot_logical[
            torch.randint(0, hot_logical.numel(), (K - 24,), device=dev)
        ]
        row_log = torch.cat([chosen_hot, cold_logical])[torch.randperm(K, device=dev)]
        logical_indices[t] = row_log
        phys_indices_ref[t] = slot_map[row_log]

    q = torch.randn((T, H, 512), dtype=torch.bfloat16, device=dev) * 0.2
    sink = torch.randn((H,), dtype=torch.float32, device=dev)

    ref_runner = SparseMLASm120Wrapper(
        max_num_tokens=T,
        max_num_heads=H,
        d_v=512,
        kv_scale_format="ue8m0_g32_inline",
        device=dev,
    )
    tiered_runner = TieredSparseMLASm120Wrapper(
        max_num_tokens=T,
        max_num_heads=H,
        max_topk=K,
        max_miss_topk=64,
        max_unique_misses=64,
        d_v=512,
        kv_scale_format="ue8m0_g32_inline",
        device=dev,
    )

    out_ref = torch.empty((T, H, 512), dtype=torch.bfloat16, device=dev)
    ref_runner.run(
        q, full_hbm_kv, phys_indices_ref, out_ref, sm_scale=512**-0.5, attn_sink=sink
    )

    out_tiered = torch.empty_like(out_ref)
    tiered_runner.run(
        q,
        hbm_kv,
        host_kv,
        logical_indices,
        out_tiered,
        sm_scale=512**-0.5,
        slot_map=slot_map,
        attn_sink=sink,
    )

    unique_misses, overflow = tiered_runner.last_partition_stats()
    assert unique_misses == 24
    assert overflow == 0
    torch.testing.assert_close(out_tiered, out_ref, atol=1e-2, rtol=1e-2)


def test_sub_capacity_views_intrawarp_dups_odd_stride_and_layouts() -> None:
    """Covers C1 (sub-capacity T/H/K/miss_topk_window), C3 (intra-warp duplicate
    cold rows), C4 (odd output head stride), 2-D/4-D KV views, 3-D strided indices
    with -1 masks, epoch wraparound, num_tokens=0, n_host=0, and n_hbm=0."""
    torch.manual_seed(99)
    dev = torch.device("cuda:0")

    # Pre-allocate larger wrapper, run with strictly smaller T, H, K, miss_topk_window
    runner = TieredSparseMLASm120Wrapper(
        max_num_tokens=8,
        max_num_heads=64,
        max_topk=512,
        max_miss_topk=256,
        max_unique_misses=512,
        d_v=512,
        kv_scale_format="pow2_fp32",
        device=dev,
    )

    T, H, K = 3, 32, 256
    n_hbm, n_host = 256, 256
    full_hbm_kv = _make_inline_kv_rows(n_hbm + n_host, "dsv3_2", dev)
    # 2-D HBM layout [N_hbm, 656] and 4-D pinned host layout [N_host, 1, 1, 656]
    hbm_kv_2d = full_hbm_kv[:n_hbm, 0, :].contiguous()
    host_kv_4d = full_hbm_kv[n_hbm:].unsqueeze(2).cpu().pin_memory()

    q = torch.randn((T, H, 576), dtype=torch.bfloat16, device=dev) * 0.2
    sink = torch.randn((H,), dtype=torch.float32, device=dev)

    # Strided 3-D indices [T, 1, K] containing -1 padding + 32 identical cold rows
    # in a single warp (C3 regression test)
    padded_idx = torch.full((T, 1, K + 32), -1, dtype=torch.int32, device=dev)
    padded_idx[:, 0, :32] = n_hbm + 13  # all 32 lanes hit the exact same cold row!
    padded_idx[:, 0, 32:64] = torch.tensor(
        [n_hbm + 7, n_hbm + 7, n_hbm + 42, -1] * 8, dtype=torch.int32, device=dev
    )
    padded_idx[:, 0, 64:K] = torch.randint(
        0, n_hbm, (T, K - 64), dtype=torch.int32, device=dev
    )
    indices_3d_strided = padded_idx[:, :, :K]
    assert not indices_3d_strided.is_contiguous()

    # Non-contiguous output with odd head stride (513 bf16 = 1026B, 2B-aligned odd heads!)
    full_out_padded = torch.empty((T, H, 513), dtype=torch.bfloat16, device=dev)
    out_odd_stride = full_out_padded[:, :, :512]
    assert out_odd_stride.stride(1) == 513

    # Force 32-bit epoch wraparound (0xFFFFFFFF -> 1) on next ResetKernel
    runner._state_buf[2] = -1

    lse_tiered = runner.run(
        q,
        hbm_kv_2d,
        host_kv_4d,
        indices_3d_strided,
        out_odd_stride,
        sm_scale=576**-0.5,
        attn_sink=sink,
        return_lse=True,
        miss_topk_window=128,
    )
    assert lse_tiered is not None
    u_cnt, overflow = runner.last_partition_stats()
    assert u_cnt == 3  # {13, 7, 42}
    assert overflow == 0

    ref_runner = SparseMLASm120Wrapper(
        max_num_tokens=T,
        max_num_heads=H,
        d_v=512,
        kv_scale_format="pow2_fp32",
        device=dev,
    )
    out_ref = torch.empty((T, H, 512), dtype=torch.bfloat16, device=dev)
    lse_ref = torch.empty((T, H), dtype=torch.float32, device=dev)
    ref_runner.run(
        q,
        full_hbm_kv,
        indices_3d_strided.contiguous(),
        out_ref,
        sm_scale=576**-0.5,
        attn_sink=sink,
        out_lse=lse_ref,
    )
    torch.testing.assert_close(out_odd_stride, out_ref, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(lse_tiered, lse_ref, atol=1e-3, rtol=1e-3)

    # Edge case: num_tokens == 0
    empty_q = torch.empty((0, H, 576), dtype=torch.bfloat16, device=dev)
    empty_idx = torch.empty((0, K), dtype=torch.int32, device=dev)
    empty_out = torch.empty((0, H, 512), dtype=torch.bfloat16, device=dev)
    empty_lse = runner.run(
        empty_q,
        hbm_kv_2d,
        host_kv_4d,
        empty_idx,
        empty_out,
        sm_scale=576**-0.5,
        return_lse=True,
    )
    assert empty_lse is not None and empty_lse.shape == (0, H)

    # Edge case: n_host == 0 (empty CPU tensor where PyTorch reports is_pinned()==False)
    empty_host_kv = torch.empty((0, 1, 656), dtype=torch.uint8, device="cpu")
    hot_only_idx = torch.randint(0, n_hbm, (T, K), dtype=torch.int32, device=dev)
    out_hot_only = torch.empty((T, H, 512), dtype=torch.bfloat16, device=dev)
    runner.run(
        q, hbm_kv_2d, empty_host_kv, hot_only_idx, out_hot_only, sm_scale=576**-0.5
    )
    ref_runner.run(q, full_hbm_kv[:n_hbm], hot_only_idx, out_ref, sm_scale=576**-0.5)
    torch.testing.assert_close(out_hot_only, out_ref, atol=1e-2, rtol=1e-2)

    # Edge case: n_hbm == 0 (100% cold host cache)
    empty_hbm_kv = torch.empty((0, 1, 656), dtype=torch.uint8, device=dev)
    cold_only_idx = torch.randint(0, n_host, (T, K), dtype=torch.int32, device=dev)
    out_cold_only = torch.empty((T, H, 512), dtype=torch.bfloat16, device=dev)
    runner.run(
        q, empty_hbm_kv, host_kv_4d, cold_only_idx, out_cold_only, sm_scale=576**-0.5
    )
    ref_runner.run(q, full_hbm_kv[n_hbm:], cold_only_idx, out_ref, sm_scale=576**-0.5)
    torch.testing.assert_close(out_cold_only, out_ref, atol=1e-2, rtol=1e-2)


def test_tiered_sparse_mla_cudagraph_dynamic_miss_rates_nondefault_stream() -> None:
    torch.manual_seed(123)
    dev = torch.device("cuda:0")
    T, H, K = 4, 64, 512
    n_hbm, n_host = 1024, 1024

    full_hbm_kv = _make_inline_kv_rows(n_hbm + n_host, "dsv3_2", dev)
    hbm_kv = full_hbm_kv[:n_hbm].contiguous()
    host_kv = full_hbm_kv[n_hbm:].cpu().pin_memory()

    static_q = torch.randn((T, H, 576), dtype=torch.bfloat16, device=dev) * 0.2
    static_indices = torch.randint(0, n_hbm, (T, K), dtype=torch.int32, device=dev)
    static_sink = torch.randn((H,), dtype=torch.float32, device=dev)
    static_out = torch.empty((T, H, 512), dtype=torch.bfloat16, device=dev)
    static_lse = torch.empty((T, H), dtype=torch.float32, device=dev)

    ref_runner = SparseMLASm120Wrapper(
        max_num_tokens=T,
        max_num_heads=H,
        d_v=512,
        kv_scale_format="pow2_fp32",
        device=dev,
    )
    tiered_runner = flashinfer.mla.TieredSparseMLASm120Wrapper(
        max_num_tokens=T,
        max_num_heads=H,
        max_topk=K,
        max_miss_topk=256,
        d_v=512,
        kv_scale_format="pow2_fp32",
        device=dev,
    )

    capture_stream = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(capture_stream):
        for _ in range(2):
            tiered_runner.run(
                static_q,
                hbm_kv,
                host_kv,
                static_indices,
                static_out,
                sm_scale=576**-0.5,
                attn_sink=static_sink,
                out_lse=static_lse,
            )
    capture_stream.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=capture_stream):
        tiered_runner.run(
            static_q,
            hbm_kv,
            host_kv,
            static_indices,
            static_out,
            sm_scale=576**-0.5,
            attn_sink=static_sink,
            out_lse=static_lse,
        )

    # Replay single captured graph across varying miss ratios (0%, 10%, 35%, 0%)
    for miss_count in (0, 48, 180, 0):
        new_q = torch.randn_like(static_q) * 0.2
        new_idx = torch.empty_like(static_indices)
        for t in range(T):
            hits = torch.randint(
                0, n_hbm, (K - miss_count,), dtype=torch.int32, device=dev
            )
            misses = torch.randint(
                n_hbm, n_hbm + n_host, (miss_count,), dtype=torch.int32, device=dev
            )
            new_idx[t] = torch.cat([hits, misses])[torch.randperm(K, device=dev)]

        with torch.cuda.stream(capture_stream):
            static_q.copy_(new_q)
            static_indices.copy_(new_idx)
            g.replay()
        capture_stream.synchronize()

        out_ref = torch.empty_like(static_out)
        lse_ref = torch.empty_like(static_lse)
        ref_runner.run(
            static_q,
            full_hbm_kv,
            static_indices,
            out_ref,
            sm_scale=576**-0.5,
            attn_sink=static_sink,
            out_lse=lse_ref,
        )
        torch.testing.assert_close(static_out, out_ref, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(static_lse, lse_ref, atol=1e-3, rtol=1e-3)


def test_validation_overflow_and_special_floats() -> None:
    dev = torch.device("cuda:0")
    T, H, K = 2, 16, 128
    hbm_kv = _make_inline_kv_rows(64, "dsv4_1_inline", dev)
    unpinned_host_kv = torch.zeros((64, 1, 528), dtype=torch.uint8, device="cpu")
    pinned_host_kv = _make_inline_kv_rows(64, "dsv4_1_inline", dev).cpu().pin_memory()
    q = torch.randn((T, H, 512), dtype=torch.bfloat16, device=dev)
    idx = torch.zeros((T, K), dtype=torch.int32, device=dev)
    out = torch.empty((T, H, 512), dtype=torch.bfloat16, device=dev)

    runner = TieredSparseMLASm120Wrapper(
        max_num_tokens=T,
        max_num_heads=H,
        max_topk=K,
        max_miss_topk=16,
        max_unique_misses=8,
        d_v=512,
        kv_scale_format="ue8m0_g32_inline",
        device=dev,
    )

    with pytest.raises(ValueError, match="pin_memory=True"):
        runner.run(q, hbm_kv, unpinned_host_kv, idx, out, sm_scale=512**-0.5)

    # Wrong output shape / dtype
    with pytest.raises(ValueError, match="output must have shape"):
        runner.run(
            q,
            hbm_kv,
            pinned_host_kv,
            idx,
            torch.empty((T, H, 256), dtype=torch.bfloat16, device=dev),
            sm_scale=512**-0.5,
        )
    with pytest.raises(ValueError, match="output must have dtype"):
        runner.run(
            q,
            hbm_kv,
            pinned_host_kv,
            idx,
            torch.empty((T, H, 512), dtype=torch.float16, device=dev),
            sm_scale=512**-0.5,
        )

    # Wrong topk_length / slot_map / attn_sink / out_lse dtypes
    with pytest.raises(ValueError, match="topk_length must be torch.int32"):
        runner.run(
            q,
            hbm_kv,
            pinned_host_kv,
            idx,
            out,
            sm_scale=512**-0.5,
            topk_length=torch.tensor([64, 64], dtype=torch.int64, device=dev),
        )
    with pytest.raises(ValueError, match="slot_map must be 1-D torch.int32"):
        runner.run(
            q,
            hbm_kv,
            pinned_host_kv,
            idx,
            out,
            sm_scale=512**-0.5,
            slot_map=torch.arange(128, dtype=torch.int64, device=dev),
        )
    with pytest.raises(ValueError, match="attn_sink must be torch.float32"):
        runner.run(
            q,
            hbm_kv,
            pinned_host_kv,
            idx,
            out,
            sm_scale=512**-0.5,
            attn_sink=torch.zeros((H,), dtype=torch.bfloat16, device=dev),
        )
    with pytest.raises(ValueError, match="out_lse must be torch.float32"):
        runner.run(
            q,
            hbm_kv,
            pinned_host_kv,
            idx,
            out,
            sm_scale=512**-0.5,
            out_lse=torch.zeros((T, H), dtype=torch.bfloat16, device=dev),
        )

    # Trigger all 3 overflow bitmask flags (bit 1: unique cap, bit 2: range, bit 4: miss_topk)
    overflow_idx = torch.arange(64, 64 + 32, dtype=torch.int32, device=dev).repeat(T, 4)
    overflow_idx[0, 0] = 99999  # out-of-range physical index -> bit 2
    runner.run(
        q,
        hbm_kv,
        pinned_host_kv,
        overflow_idx,
        out,
        sm_scale=512**-0.5,
        miss_topk_window=4,
    )
    _, overflow_flag = runner.last_partition_stats()
    assert (overflow_flag & 1) != 0
    assert (overflow_flag & 2) != 0
    assert (overflow_flag & 4) != 0

    # Verify NaN and +inf attn_sink propagation without NaN corruption on +inf
    zero_len = torch.zeros((T,), dtype=torch.int32, device=dev)
    special_sink = torch.zeros((H,), dtype=torch.float32, device=dev)
    special_sink[0] = float("nan")
    special_sink[1] = float("inf")
    lse_special = runner.run(
        q,
        hbm_kv,
        pinned_host_kv,
        idx,
        out,
        sm_scale=512**-0.5,
        topk_length=zero_len,
        attn_sink=special_sink,
        return_lse=True,
    )
    assert lse_special is not None
    assert torch.isnan(lse_special[:, 0]).all()
    assert torch.isnan(out[:, 0, :]).all()
    assert torch.isposinf(lse_special[:, 1]).all()
    assert torch.all(out[:, 1, :] == 0)
