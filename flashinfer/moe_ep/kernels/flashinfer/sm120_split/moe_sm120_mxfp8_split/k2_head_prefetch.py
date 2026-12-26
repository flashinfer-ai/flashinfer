"""K2 idle-window active-expert FC2 weight L2 prefetch (head_reclaim).

During K1's startup window (right after K1 publishes exact 8-rank active-expert
counts to ``k2tot`` / ``k2meta`` at ``k1_dbar``), K2's compute warps are
otherwise idle waiting on the scheduler queue. A throttled subset of K2 CTAs
(``cfg.max_ctas``) issues ``prefetch.global.L2`` for active experts' FC2 weights
in K2 consumption order, bounded by both a byte cap (``cfg.max_bytes``) and a
wall-clock budget (``cfg.budget_ns``), and aborts immediately when K2's
``sched_warp`` signals work arrival via ``head_pf_smem[0]``.
"""

import cutlass
import cutlass.cute as cute

from .moe_utils import _nanosleep
from .sm120_ptx_helpers import (
    ld_volatile_shared_i32,
    prefetch_global_l2,
)
from .split_timestamp import read_globaltimer


@cute.jit
def run_k2_head_prefetch(
    cfg,
    head_pf_smem,
    cta_linear_id: cutlass.Int32,
    grid_ctas: cutlass.Int32,
    compute_warp: cutlass.Int32,
    lane_idx: cutlass.Int32,
    n_compute_warps: cutlass.Constexpr,
    bar_id: cutlass.Constexpr,
) -> None:
    active_cta = cutlass.Boolean(True)
    if cutlass.const_expr(cfg.max_ctas > 0):
        active_cta = cta_linear_id < cutlass.Int32(cfg.max_ctas)
    if active_cta:
        E = cutlass.const_expr(cfg.num_experts)
        n_threads = cutlass.const_expr(32 * n_compute_warps)
        eff_ctas = grid_ctas
        if cutlass.const_expr(cfg.max_ctas > 0):
            if cutlass.Int32(cfg.max_ctas) < eff_ctas:
                eff_ctas = cutlass.Int32(cfg.max_ctas)
        s_pf = cute.make_tensor(head_pf_smem, cute.make_layout(256))
        comp_tid = compute_warp * cutlass.Int32(32) + lane_idx
        stride_lines = cutlass.Int64(eff_ctas) * cutlass.Int64(n_threads)
        start_line = (
            cutlass.Int64(cta_linear_id) * cutlass.Int64(n_threads)
            + cutlass.Int64(comp_tid)
        )

        ep_ptr = cute.make_ptr(
            cutlass.Int64,
            cutlass.Int64(cfg.epoch_addr),
            cute.AddressSpace.gmem,
            assumed_align=8,
        )
        km_ptr = cute.make_ptr(
            cutlass.Int64,
            cutlass.Int64(cfg.k2meta_addr),
            cute.AddressSpace.gmem,
            assumed_align=8,
        )
        epoch = cute.arch.load(ep_ptr, cutlass.Int64, sem="acquire", scope="gpu")

        # Single thread waits for K1's exact active-expert list (k2meta >= epoch)
        # or early wakeup from sched_warp (head_pf_smem[0] != 0).
        if compute_warp == cutlass.Int32(0) and lane_idx == cutlass.Int32(0):
            stopped = ld_volatile_shared_i32(head_pf_smem)
            meta = cute.arch.load(km_ptr, cutlass.Int64, sem="acquire", scope="gpu")
            while meta < epoch and stopped == cutlass.Int32(0):
                _nanosleep(200)
                stopped = ld_volatile_shared_i32(head_pf_smem)
                meta = cute.arch.load(km_ptr, cutlass.Int64, sem="acquire", scope="gpu")
            cnt = cutlass.Int32(0)
            if stopped == cutlass.Int32(0):
                tot = cute.make_tensor(
                    cute.make_ptr(
                        cutlass.Int32,
                        cutlass.Int64(cfg.k2tot_addr),
                        cute.AddressSpace.gmem,
                        assumed_align=4,
                    ),
                    cute.make_layout(E),
                )
                e = cutlass.Int32(0)
                while e < cutlass.Int32(E):
                    if tot[e] > cutlass.Int32(0):
                        s_pf[cutlass.Int32(2) + cnt] = e
                        cnt = cnt + cutlass.Int32(1)
                    e = e + cutlass.Int32(1)
            s_pf[cutlass.Int32(1)] = cnt

        cute.arch.barrier(barrier_id=bar_id, number_of_threads=n_threads)
        nk2 = s_pf[cutlass.Int32(1)]
        if nk2 > cutlass.Int32(0):
            t_start = read_globaltimer()
            t_end = t_start + cutlass.Int64(cfg.budget_ns)
            per = cutlass.Int64(cfg.fc2_per_exp)
            base = cutlass.Int64(cfg.fc2_addr)
            lines_per_exp = per // cutlass.Int64(128)
            lim_b = cutlass.Int64(cfg.max_bytes)
            max_b = cutlass.Int64(nk2) * per
            if max_b < lim_b:
                lim_b = max_b
            lim_lines = lim_b // cutlass.Int64(128)
            stopped = ld_volatile_shared_i32(head_pf_smem)
            now = t_start
            l = start_line
            issued = cutlass.Int32(0)
            while l < lim_lines and stopped == cutlass.Int32(0) and now < t_end:
                ki = cutlass.Int32(l // lines_per_exp)
                in_exp = l - cutlass.Int64(ki) * lines_per_exp
                el = s_pf[cutlass.Int32(2) + ki]
                prefetch_global_l2(
                    base + cutlass.Int64(el) * per + in_exp * cutlass.Int64(128)
                )
                l = l + stride_lines
                issued = issued + cutlass.Int32(1)
                if issued == cutlass.Int32(cfg.check_stride):
                    issued = cutlass.Int32(0)
                    stopped = ld_volatile_shared_i32(head_pf_smem)
                    now = read_globaltimer()
