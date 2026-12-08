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

from typing import Callable

import torch

from flashinfer.jit.tiered_sparse_mla import gen_tiered_sparse_mla_module
from flashinfer.mla import SparseMLASm120Wrapper, TieredSparseMLASm120Wrapper


def _make_inline_kv(num_rows: int, family: str, dev: torch.device) -> torch.Tensor:
    row_bytes = 656 if family == "dsv3_2" else 528
    kv = torch.zeros((num_rows, 1, row_bytes), dtype=torch.uint8, device=dev)
    fp8 = (torch.randn((num_rows, 1, 512), device=dev) * 0.3).to(torch.float8_e4m3fn)
    kv[:, :, :512] = fp8.view(torch.uint8)
    if family == "dsv3_2":
        kv[:, :, 512:528] = torch.ones(
            (num_rows, 1, 4), dtype=torch.float32, device=dev
        ).view(torch.uint8)
        kv[:, :, 528:656] = (
            torch.randn((num_rows, 1, 64), dtype=torch.bfloat16, device=dev) * 0.2
        ).view(torch.uint8)
    else:
        kv[:, :, 512:528] = 127
    return kv


def _bench_graph_us(
    fn: Callable[[], object], warmup: int = 15, iters: int = 100
) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()

    for _ in range(10):
        g.replay()
    torch.cuda.synchronize()

    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)
    start_ev.record()
    for _ in range(iters):
        g.replay()
    end_ev.record()
    torch.cuda.synchronize()
    return (start_ev.elapsed_time(end_ev) * 1000.0) / iters


def run_benchmark() -> None:
    """Compare 4 execution modes under CUDA Graph replay on SM120:
    1. HBM-Oracle   : 100% HBM-resident KV cache (0 B PCIe transfer lower bound)
    2. Sync-NoDedup : Single-stream index remap + un-deduplicated UVA gather + Full MLA
    3. Sync-Dedup   : Single-stream deduplicated partition + UVA gather + Split MLA
    4. Ours(Tiered) : TieredSparseMLASm120Wrapper (Dual-Stream Overlap + Deduplication)
    """
    dev = torch.device("cuda:0")
    wake = torch.randn((4096, 4096), dtype=torch.bfloat16, device=dev)
    for _ in range(20):
        _ = wake @ wake
    torch.cuda.synchronize()
    del wake

    h_probe = torch.empty((64 * 1024 * 1024,), dtype=torch.uint8, pin_memory=True)
    d_probe = torch.empty_like(h_probe, device=dev)
    for _ in range(5):
        d_probe.copy_(h_probe, non_blocking=True)
    torch.cuda.synchronize()
    s_ev = torch.cuda.Event(enable_timing=True)
    e_ev = torch.cuda.Event(enable_timing=True)
    s_ev.record()
    for _ in range(20):
        d_probe.copy_(h_probe, non_blocking=True)
    e_ev.record()
    torch.cuda.synchronize()
    h2d_bw = (64 * 1024 * 1024 * 20) / (s_ev.elapsed_time(e_ev) * 1e6)
    del h_probe, d_probe

    print(
        f"Device: {torch.cuda.get_device_name(dev)} | "
        f"Measured Bulk H2D PCIe BW: {h2d_bw:.2f} GB/s"
    )
    mod = gen_tiered_sparse_mla_module().build_and_load()

    H = 128
    K = 2048
    n_hbm = 16384
    n_host = 65536

    for family, d_qk, fmt, row_bytes in [
        ("dsv3_2", 576, "pow2_fp32", 656),
        ("dsv4_1_inline", 512, "ue8m0_g32_inline", 528),
    ]:
        print(
            f"\n============== {family.upper()} "
            f"(H={H}, K={K}, row={row_bytes}B) =============="
        )
        print(
            f"{'T':>3} | {'Miss%':>5} | {'Shared':>6} | {'HBM-Oracle':>10} | "
            f"{'Sync-NoDedup':>12} | {'Sync-Dedup':>10} | {'Ours(Tiered)':>12} | "
            f"{'vs NoDedup':>10} | {'vs SyncDedup':>12}"
        )
        print("-" * 108)

        full_hbm_kv = _make_inline_kv(n_hbm + n_host, family, dev)
        hbm_kv = full_hbm_kv[:n_hbm].contiguous()
        host_kv = full_hbm_kv[n_hbm:].cpu().pin_memory()

        for T, shared_ratio in [
            (8, 0.5),
            (16, 0.5),
            (32, 0.5),
            (16, 0.75),
            (16, 0.0),
        ]:
            q = torch.randn((T, H, d_qk), dtype=torch.bfloat16, device=dev) * 0.2
            sink = torch.randn((H,), dtype=torch.float32, device=dev)
            out_oracle = torch.empty((T, H, 512), dtype=torch.bfloat16, device=dev)
            out_nodedup = torch.empty((T, H, 512), dtype=torch.bfloat16, device=dev)
            out_dedup = torch.empty((T, H, 512), dtype=torch.bfloat16, device=dev)
            out_ours = torch.empty((T, H, 512), dtype=torch.bfloat16, device=dev)

            base_runner = SparseMLASm120Wrapper(
                max_num_tokens=T,
                max_num_heads=H,
                d_v=512,
                kv_scale_format=fmt,
                device=dev,
            )

            for miss_pct in (0.10, 0.15, 0.20):
                num_miss = int(round(K * miss_pct))
                num_shared = int(round(num_miss * shared_ratio))
                num_priv = num_miss - num_shared
                miss_cap = max(64, ((num_miss + 63) // 64) * 64)

                shared_cold = torch.randint(
                    n_hbm, n_hbm + n_host, (num_shared,), dtype=torch.int32, device=dev
                )
                indices = torch.empty((T, K), dtype=torch.int32, device=dev)
                for t in range(T):
                    hits = torch.randint(
                        0, n_hbm, (K - num_miss,), dtype=torch.int32, device=dev
                    )
                    priv_cold = torch.randint(
                        n_hbm,
                        n_hbm + n_host,
                        (num_priv,),
                        dtype=torch.int32,
                        device=dev,
                    )
                    row = torch.cat([hits, shared_cold, priv_cold])
                    indices[t] = row[torch.randperm(K, device=dev)]

                # 1. HBM-Oracle (0% PCIe transfer)
                t_oracle = _bench_graph_us(
                    lambda: base_runner.run(
                        q,
                        full_hbm_kv,
                        indices,
                        out_oracle,
                        sm_scale=d_qk**-0.5,
                        attn_sink=sink,
                    )
                )

                # 2. Sync-NoDedup: map each cold miss to its own distinct scratch slot
                # n_hbm .. n_hbm + T * num_miss - 1 (numerically exact vs HBM-Oracle!)
                block_hot_kv = torch.cat(
                    [
                        hbm_kv,
                        torch.empty(
                            (T * num_miss, 1, row_bytes),
                            dtype=torch.uint8,
                            device=dev,
                        ),
                    ],
                    dim=0,
                )
                miss_mask = indices >= n_hbm
                raw_miss_rows = (indices[miss_mask] - n_hbm).contiguous()
                block_state = torch.tensor(
                    [T * num_miss, 0, 1, 0], dtype=torch.int32, device=dev
                )
                scratch_ids = torch.zeros_like(indices)
                scratch_ids[miss_mask] = torch.arange(
                    n_hbm, n_hbm + T * num_miss, dtype=torch.int32, device=dev
                )
                remapped_indices = torch.empty_like(indices)

                def _sync_nodedup_fn() -> None:
                    torch.where(
                        indices >= n_hbm, scratch_ids, indices, out=remapped_indices
                    )
                    mod.tiered_sparse_mla_uva_gather(
                        host_kv,
                        row_bytes,
                        block_hot_kv[n_hbm:, 0, :],
                        row_bytes,
                        row_bytes,
                        raw_miss_rows,
                        block_state,
                        24,
                    )
                    base_runner.run(
                        q,
                        block_hot_kv,
                        remapped_indices,
                        out_nodedup,
                        sm_scale=d_qk**-0.5,
                        attn_sink=sink,
                    )

                t_sync_nodedup = _bench_graph_us(_sync_nodedup_fn)
                torch.testing.assert_close(
                    out_nodedup, out_oracle, atol=1e-2, rtol=1e-2
                )

                # 3. Ours: TieredSparseMLASm120Wrapper (Dual-Stream Overlap + Dedup)
                tiered_runner = TieredSparseMLASm120Wrapper(
                    max_num_tokens=T,
                    max_num_heads=H,
                    max_topk=K,
                    max_miss_topk=miss_cap,
                    max_unique_misses=T * miss_cap,
                    d_v=512,
                    kv_scale_format=fmt,
                    device=dev,
                )

                # 3a. Sync-Dedup: identical deduplicated pipeline serialized on 1 stream
                hit_idx_v = tiered_runner._hit_indices_flat[: T * K].view(T, K)
                miss_idx_v = tiered_runner._miss_staging_indices_flat[
                    : T * miss_cap
                ].view(T, miss_cap)
                out_hit_v = tiered_runner._out_hit_flat[: T * H * 512].view(T, H, 512)
                lse_hit_v = tiered_runner._lse_hit_flat[: T * H].view(T, H)
                out_miss_v = tiered_runner._out_miss_flat[: T * H * 512].view(T, H, 512)
                lse_miss_v = tiered_runner._lse_miss_flat[: T * H].view(T, H)
                staging_view = tiered_runner._staging_bytes[
                    : tiered_runner._max_unique_misses * row_bytes
                ].view(tiered_runner._max_unique_misses, 1, row_bytes)

                def _sync_dedup_fn() -> None:
                    mod.tiered_sparse_mla_partition(
                        indices,
                        None,
                        None,
                        n_hbm,
                        n_host,
                        tiered_runner._hash_keys,
                        tiered_runner._hash_vals,
                        tiered_runner._state_buf,
                        hit_idx_v,
                        tiered_runner._hit_topk_length,
                        miss_idx_v,
                        tiered_runner._miss_topk_length,
                        tiered_runner._unique_host_rows,
                    )
                    mod.tiered_sparse_mla_uva_gather(
                        host_kv,
                        row_bytes,
                        staging_view,
                        row_bytes,
                        row_bytes,
                        tiered_runner._unique_host_rows,
                        tiered_runner._state_buf,
                        tiered_runner._num_io_ctas,
                    )
                    tiered_runner._mla_runner.run(
                        q,
                        hbm_kv,
                        hit_idx_v,
                        out_hit_v,
                        sm_scale=d_qk**-0.5,
                        topk_length=tiered_runner._hit_topk_length,
                        out_lse=lse_hit_v,
                    )
                    tiered_runner._mla_runner.run(
                        q,
                        staging_view,
                        miss_idx_v,
                        out_miss_v,
                        sm_scale=d_qk**-0.5,
                        topk_length=tiered_runner._miss_topk_length,
                        out_lse=lse_miss_v,
                    )
                    mod.tiered_sparse_mla_lse_combine(
                        out_hit_v,
                        lse_hit_v,
                        out_miss_v,
                        lse_miss_v,
                        tiered_runner._hit_topk_length,
                        tiered_runner._miss_topk_length,
                        sink,
                        out_dedup,
                        None,
                        1.0,
                    )

                t_sync_dedup = _bench_graph_us(_sync_dedup_fn)
                torch.testing.assert_close(out_dedup, out_oracle, atol=1e-2, rtol=1e-2)

                t_ours = _bench_graph_us(
                    lambda: tiered_runner.run(
                        q,
                        hbm_kv,
                        host_kv,
                        indices,
                        out_ours,
                        sm_scale=d_qk**-0.5,
                        attn_sink=sink,
                    )
                )
                torch.testing.assert_close(out_ours, out_oracle, atol=1e-2, rtol=1e-2)

                sp_nodedup = t_sync_nodedup / t_ours
                sp_dedup = t_sync_dedup / t_ours
                print(
                    f"{T:>3} | {int(miss_pct * 100):>4}% | "
                    f"{int(shared_ratio * 100):>5}% | {t_oracle:>8.1f}us | "
                    f"{t_sync_nodedup:>10.1f}us | {t_sync_dedup:>8.1f}us | "
                    f"{t_ours:>10.1f}us | {sp_nodedup:>9.2f}x | {sp_dedup:>11.2f}x"
                )


if __name__ == "__main__":
    run_benchmark()
