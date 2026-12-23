# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""The attention kernel body: scaffolding (smem, pipelines, TMEM) and the composition of the role
blocks. ``grid`` CTAs walk the work units persistently
(``plan.py``); warps: ``n_wg`` softmax warpgroups (all on every tile, warpgroup k holding key slice k), the
correction warpgroup (which also owns the rows' statistics chain), the MMA warp, the load warp and empty
warps completing the last warpgroup (``operands.Roles``). A split unit whose group folds in-kernel
(``F_GROUP >= 0``) counts its arrival on the group's counter after its partial rows are visible; the last
arriver runs the group's chunk-order fold (``fixup.fold_row``) and writes the output rows.

Every floating-point op outside the two MMAs and ``ex2`` goes through ``CuteF32``; the reduction
trees come from ``canon`` plans; the arithmetic functions are ``spec.py``'s.

The low-bit-KV kernels (``kv_fmt`` ``"e4m3"`` / ``"e5m2"`` / ``"nvfp4"``) differ in one role: the load warp's TMA stages the raw
cache bytes and the conversion warps (the two empty warps and a further warpgroup: ``convert.py``) fill the bf16 ring from them,
through a thread-to-UMMA ring pipeline; the epilogue takes the value scale ``vs`` (``fixup.finish``). Every other role is the
bf16 kernel's code. The token-head-scale kernels (``"e4m3th"`` / ``"e5m2th"``) run the fp8-KV kernels' staging and conversion; the
conversion threads also fetch every tile's per-(key, KV head) binary32 scales (``mKsf`` / ``mVsf``) into a smem side ring, the
softmax multiplies each key's score and each key's probability by them (``softmax.py``), and the epilogue is the bf16 kernel's.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
from cutlass import Float32, Int32
from cutlass.cute.nvgpu import cpasync
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

from ....batch_invariant import canon
from ..plan import (
    F_CHUNK_HI,
    F_CHUNK_LO,
    F_GROUP,
    F_KEY_LO,
    F_KVHEAD,
    F_KVLEN,
    F_MODE,
    F_QBASE,
    F_QLEN,
    F_QTOK0,
    F_REQ,
    F_ROWS,
    F_SLOT,
    F_TILE_HI,
    F_TILE_LO,
    F_VIS,
    N_UNITS,
)
from ..spec import MASK_CAUSAL
from .convert import convert_unit, load_q_unit, stage_unit
from .correction import correction_loop, correction_loop_q2, fold_group
from .mma import mma_loop, mma_loop_q2, unit_first_key
from .operands import (
    ACC_DTYPE,
    BAR_CORRECTION,
    BAR_TMEM_ALLOC,
    Q_ROWS,
    TMEM_COLS,
    StaticPlan,
    TmaSetup,
    shared_storage_struct,
)
from .producer import load_loop, load_loop_q2
from .softmax import softmax_loop


def _thread_group(n):
    return pipeline.CooperativeGroup(pipeline.Agent.Thread, n)


@cute.jit
def tmem_views(
    st,
    qk_thr_mma: cute.TiledMma,
    pv_thr_mma: cute.TiledMma,
    p_tmem_layout: cute.ComposedLayout,
    tmem_ptr: cute.Pointer,
):
    """S, O_c, O_m accumulators and the PV A-operand view of P at the static TMEM column offsets (``O_m`` is ``None`` when it
    lives in the global scratch: D = 256)."""
    s_shape = qk_thr_mma.partition_shape_C((Q_ROWS, st.T))
    tStS = cute.make_tensor(
        tmem_ptr + st.tmem_s, qk_thr_mma.make_fragment_C(s_shape).layout
    )
    o_shape = pv_thr_mma.partition_shape_C((Q_ROWS, st.D))
    o_layout = pv_thr_mma.make_fragment_C(o_shape).layout
    tOtOc = cute.make_tensor(tmem_ptr + st.tmem_oc, o_layout)
    tOtOm = None
    if cutlass.const_expr(st.om_tmem):
        tOtOm = cute.make_tensor(tmem_ptr + st.tmem_om, o_layout)
    tP = cute.make_tensor(tStS.iterator, p_tmem_layout.outer)
    tOrP_ = pv_thr_mma.make_fragment_A(tP)[None, None, None, 0]
    tOrP = cute.make_tensor(
        cute.recast_ptr(tmem_ptr + st.tmem_p, dtype=tOrP_.dtype), tOrP_.layout
    )
    return tStS, tOtOc, tOtOm, tOrP


@cute.jit
def load_units(
    st,
    atom_q: cute.CopyAtom,
    tQ: cute.Tensor,
    atom_q_rep: cute.CopyAtom,
    tQr: cute.Tensor,
    atom_k: cute.CopyAtom,
    tK: cute.Tensor,
    atom_v: cute.CopyAtom,
    tV: cute.Tensor,
    sQ_view: cute.Tensor,
    sQ_rep_view: cute.Tensor,
    sKV_view: cute.Tensor,
    q_prod,
    kv_prod,
    mKvIndptr: cute.Tensor,
    mKvIndices: cute.Tensor,
    mDesc: cute.Tensor,
    first: Int32,
    num_units: Int32,
    walk: Int32,
    part: cutlass.Constexpr,
):
    """The unit walk of issuing warp ``part``: the load warp (0: Q, then its K / V boxes) or, under the split placement, one of the
    other issuing warps (its share of every K / V slot)."""
    if cutlass.const_expr(st.q2):
        for u in range(first, num_units, walk):
            ua = 2 * u
            ub = ua + 1
            q_prod, kv_prod = load_loop_q2(
                st,
                atom_q,
                tQ,
                atom_q_rep,
                tQr,
                atom_k,
                tK,
                atom_v,
                tV,
                sQ_view,
                sQ_rep_view,
                sKV_view,
                q_prod,
                kv_prod,
                mKvIndptr,
                mKvIndices,
                mDesc[(ua, F_REQ)],
                mDesc[(ua, F_KVHEAD)],
                mDesc[(ua, F_QBASE)] + mDesc[(ua, F_QTOK0)],
                mDesc[(ua, F_ROWS)],
                mDesc[(ua, F_TILE_LO)],
                mDesc[(ua, F_TILE_HI)],
                mDesc[(ub, F_QBASE)] + mDesc[(ub, F_QTOK0)],
                mDesc[(ub, F_ROWS)],
                mDesc[(ub, F_TILE_LO)],
                mDesc[(ub, F_TILE_HI)],
                part,
            )
    if cutlass.const_expr(not st.q2):
        for u in range(first, num_units, walk):
            q_prod, kv_prod = load_loop(
                st,
                atom_q,
                tQ,
                atom_q_rep,
                tQr,
                atom_k,
                tK,
                atom_v,
                tV,
                sQ_view,
                sQ_rep_view,
                sKV_view,
                q_prod,
                kv_prod,
                mKvIndptr,
                mKvIndices,
                mDesc[(u, F_REQ)],
                mDesc[(u, F_QBASE)] + mDesc[(u, F_QTOK0)],
                mDesc[(u, F_KVHEAD)],
                mDesc[(u, F_ROWS)],
                mDesc[(u, F_TILE_LO)],
                mDesc[(u, F_TILE_HI)],
                part,
            )
    # Q has one issuer. Each split KV issuer walks the whole KV ring.
    if cutlass.const_expr(part == 0):
        q_prod.tail()
    kv_prod.tail()


class AttentionKernel:
    """``AttentionKernel(D, g, page, kv_slots, n_wg, q2, ragged, cap, kv_fmt, v_sf_swizzled)`` compiled once per static tuple;
    shapes, strides, the page table, the work units and the scales are runtime arguments. ``cap`` is the shared-memory capacity
    the smem plan is checked against (0: the current device's); ``kv_fmt`` the K / V cache format (``spec.KV_FMTS``);
    ``v_sf_swizzled`` the layout of an NVFP4 cache's V block scales (``StaticPlan``)."""

    def __init__(
        self,
        D: int,
        g: int,
        page: int,
        kv_slots: int,
        n_wg: int = 1,
        q2: bool = False,
        ragged: bool = False,
        hw_rowmax: bool = False,
        cap: int = 0,
        *,
        kv_fmt: str = "bf16",
        v_sf_swizzled: bool = False,
        mask_mode: str = MASK_CAUSAL,
        sinks: bool = False,
        fixed: bool = False,
    ):
        self.mask_mode = mask_mode  # what a row sees (compile-time; spec.MASK_MODES)
        self.sinks = (
            sinks  # the sink step where a row is completed: a kernel of its own
        )
        self.fixed = fixed  # a fixed launch: the unit count and the walking CTAs are read from the counts table
        self.D, self.g, self.page, self.kv_slots, self.n_wg, self.q2, self.ragged = (
            D,
            g,
            page,
            kv_slots,
            n_wg,
            q2,
            ragged,
        )
        self.hw_rowmax = hw_rowmax
        self.cap = cap
        self.kv_fmt = kv_fmt
        self.v_sf_swizzled = v_sf_swizzled

    # ------------------------------------------------------------------ host (trace time)
    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mKsf: cute.Tensor,
        mVsf: cute.Tensor,
        mO: cute.Tensor,
        mLse: cute.Tensor,
        mSink: cute.Tensor,
        mWs: cute.Tensor,
        mScratch: cute.Tensor,
        mGroups: cute.Tensor,
        mCounters: cute.Tensor,
        mDesc: cute.Tensor,
        mKvIndptr: cute.Tensor,
        mKvIndices: cute.Tensor,
        c: Float32,
        nc: Float32,
        vs: Float32,
        window_left: Int32,
        num_units: Int32,
        mCounts: cute.Tensor,
        grid: Int32,
        lse_mode: Int32,
        stream: cuda.CUstream,
    ):
        """``grid`` CTAs walk the ``num_units`` work units persistently (unit ``u`` on CTA ``u % grid``): a launch
        parameter, never a quantity that reaches the bits (I10). A kernel compiled for a fixed launch takes the unit count from
        ``mCounts`` instead (``plan.COUNT_FIELDS``), so the CTAs beyond a plan's units idle. ``mScratch`` is the per-CTA ``O_m`` scratch (``grid x 128 x D``
        fp32) when ``O_m`` is not in TMEM (D = 256), else any one-element tensor. ``vs`` is the low-bit-KV classes' value scale
        (the epilogue's one ``mul.rn``; unused by the bf16 kernel, which passes 1.0). ``mK`` / ``mV`` are the bf16 caches, or the
        fp8 caches viewed as bytes for the fp8-KV kernels, or the packed NVFP4 caches with their block scales ``mKsf`` / ``mVsf``
        (``(D / 16, page, Hkv, num_pages)`` bytes; any one-element tensor for the other kernels), or the fp8 caches with their
        per-(token, head) binary32 scales (``(page, Hkv, num_pages)``, any strides) for the token-head-scale kernels."""
        st = StaticPlan(
            self.D,
            self.g,
            self.page,
            self.kv_slots,
            self.n_wg,
            self.q2,
            self.ragged,
            self.hw_rowmax,
            self.cap,
            kv_fmt=self.kv_fmt,
            v_sf_swizzled=self.v_sf_swizzled,
            mask_mode=self.mask_mode,
        )
        st.sinks = self.sinks
        self.st = st
        tma = TmaSetup(st, mQ, mK, mV)
        self.shared_storage = shared_storage_struct(st)
        self.kernel(
            tma.atom_q,
            tma.tensor_q,
            tma.atom_q_rep,
            tma.tensor_q_rep,
            tma.atom_k,
            tma.tensor_k,
            tma.atom_v,
            tma.tensor_v,
            tma.atom_k_run,
            tma.tensor_k_run,
            tma.atom_v_run,
            tma.tensor_v_run,
            mKsf,
            mVsf,
            mO,
            mLse,
            mSink,
            mWs,
            mScratch,
            mGroups,
            mCounters,
            mDesc,
            mKvIndptr,
            mKvIndices,
            c,
            nc,
            vs,
            window_left,
            num_units,
            mCounts,
            lse_mode,
            st.qk_tiled_mma,
            st.qks_tiled_mma,
            st.pv_tiled_mma,
            st.q_smem_layout,
            st.q_view_layout,
            st.q_view_rep_layout,
            st.k_smem_layout,
            st.v_smem_layout,
            st.ring_view_layout,
            st.run_view_layout,
            st.p_tmem_layout,
        ).launch(
            grid=[grid, 1, 1],
            block=[st.roles.threads, 1, 1],
            cluster=[1, 1, 1],
            stream=stream,
            min_blocks_per_mp=1,
        )

    # ------------------------------------------------------------------ device
    @cute.kernel
    def kernel(
        self,
        atom_q: cute.CopyAtom,
        tQ: cute.Tensor,
        atom_q_rep: cute.CopyAtom,
        tQr: cute.Tensor,
        atom_k: cute.CopyAtom,
        tK: cute.Tensor,
        atom_v: cute.CopyAtom,
        tV: cute.Tensor,
        atom_k_run: cute.CopyAtom,
        tK_run: cute.Tensor,
        atom_v_run: cute.CopyAtom,
        tV_run: cute.Tensor,
        tKsf: cute.Tensor,
        tVsf: cute.Tensor,
        mO: cute.Tensor,
        mLse: cute.Tensor,
        mSink: cute.Tensor,
        mWs: cute.Tensor,
        mScratch: cute.Tensor,
        mGroups: cute.Tensor,
        mCounters: cute.Tensor,
        mDesc: cute.Tensor,
        mKvIndptr: cute.Tensor,
        mKvIndices: cute.Tensor,
        c: Float32,
        nc: Float32,
        vs: Float32,
        window_left: Int32,
        num_units: Int32,
        mCounts: cute.Tensor,
        lse_mode: Int32,
        qk_tiled_mma: cute.TiledMma,
        qks_tiled_mma: cute.TiledMma,
        pv_tiled_mma: cute.TiledMma,
        q_smem_layout: cute.ComposedLayout,
        q_view_layout: cute.ComposedLayout,
        q_view_rep_layout: cute.ComposedLayout,
        k_smem_layout: cute.ComposedLayout,
        v_smem_layout: cute.ComposedLayout,
        ring_view_layout: cute.ComposedLayout,
        run_view_layout: cute.ComposedLayout,
        p_tmem_layout: cute.ComposedLayout,
    ):
        st = self.st
        R = st.roles
        n_soft = st.softmax_threads
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        bidx, _, _ = cute.arch.block_idx()
        grid_size, _, _ = cute.arch.grid_dim()
        first = bidx
        walk = grid_size
        if cutlass.const_expr(self.fixed):
            # a fixed launch: the plan's unit count, from its counts table. A CTA beyond it walks no unit (no TMA load, no
            # global store). The walk is the launch grid's (the row body's plans have no grid of their own), so nothing
            # else stays live through the unit walk
            num_units = mCounts[N_UNITS]
        if warp_idx == R.load_warp:
            cpasync.prefetch_descriptor(atom_q)
            cpasync.prefetch_descriptor(atom_q_rep)
            cpasync.prefetch_descriptor(atom_k)
            cpasync.prefetch_descriptor(atom_v)
        if cutlass.const_expr(st.kv_warps > 1):
            if warp_idx >= R.empty_warps[0]:
                cpasync.prefetch_descriptor(atom_k)
                cpasync.prefetch_descriptor(atom_v)
        if cutlass.const_expr(st.runs):
            if warp_idx >= R.load_warp:
                cpasync.prefetch_descriptor(atom_k_run)
                cpasync.prefetch_descriptor(atom_v_run)
        Hq = tK.shape[2] * st.g  # heads of Q = kv heads x group

        # ---- scaffolding
        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        q_prod, q_cons = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.q_mbar.data_ptr(),
            num_stages=st.q_stages,
            producer_group=_thread_group(1),
            consumer_group=_thread_group(1),
            tx_count=st.q_bytes,
            defer_sync=True,
        ).make_participants()
        if cutlass.const_expr(st.lowbit):
            # the ring is filled by the conversion stage's threads (one arrival each after its fence), consumed by the UMMA
            kv_prod, kv_cons = pipeline.PipelineAsyncUmma.create(
                barrier_storage=storage.kv_mbar.data_ptr(),
                num_stages=st.n_slots,
                producer_group=_thread_group(R.convert_threads),
                consumer_group=_thread_group(1),
                defer_sync=True,
            ).make_participants()
            # the raw staging: filled by the load warp's TMA, released by one thread of every conversion warp
            raw_prod, raw_cons = pipeline.PipelineTmaAsync.create(
                barrier_storage=storage.raw_mbar.data_ptr(),
                num_stages=st.raw_stages,
                producer_group=_thread_group(1),
                consumer_group=_thread_group(len(R.convert_warps)),
                tx_count=st.raw_keys * st.raw_w,
                defer_sync=True,
            ).make_participants()
        else:
            kv_prod, kv_cons = pipeline.PipelineTmaUmma.create(
                barrier_storage=storage.kv_mbar.data_ptr(),
                num_stages=st.n_slots,
                producer_group=_thread_group(
                    st.kv_warps
                ),  # one arrival per issuing warp, each armed with the bytes of its own boxes
                consumer_group=_thread_group(1),
                tx_count=st.kv_slot_bytes,
                defer_sync=True,
            ).make_participants()
        n_stage = (
            128 if st.q2 else n_soft
        )  # threads on a tile's stage: one warpgroup under ping-pong / pairing, all otherwise
        s_pipe = pipeline.PipelineUmmaAsync.create(  # S stages (one, or two with P over S: operands.tmem_plan_for)
            barrier_storage=storage.s_mbar.data_ptr(),
            num_stages=st.s_stages,
            producer_group=_thread_group(1),
            consumer_group=_thread_group(n_stage),
            defer_sync=True,
        )
        s_prod, s_cons = s_pipe.make_participants()
        p_pipe = pipeline.PipelineAsyncUmma.create(  # P stages: one per S stage (tile n uses stage n % s_stages of both)
            barrier_storage=storage.p_mbar.data_ptr(),
            num_stages=2 if st.q2 else st.s_stages,
            producer_group=_thread_group(n_stage),
            consumer_group=_thread_group(1),
            defer_sync=True,
        )
        p_prod, p_cons = p_pipe.make_participants()
        stats_pipe = pipeline.PipelineAsync.create(
            barrier_storage=storage.stats_mbar.data_ptr(),
            num_stages=st.stats_slots,
            producer_group=_thread_group(n_stage),
            consumer_group=_thread_group(128),
            defer_sync=True,
        )
        stats_prod, stats_cons = stats_pipe.make_participants()
        o_prod, o_cons = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.o_mbar.data_ptr(),
            num_stages=1,
            producer_group=_thread_group(1),
            consumer_group=_thread_group(128),
            defer_sync=True,
        ).make_participants()
        o_prod_b = o_prod
        o_cons_b = o_cons
        if cutlass.const_expr(st.q2):  # pairing: Q tile B's own one-stage O pipeline
            o_prod_b, o_cons_b = pipeline.PipelineUmmaAsync.create(
                barrier_storage=storage.o_mbar.data_ptr() + 2,
                num_stages=1,
                producer_group=_thread_group(1),
                consumer_group=_thread_group(128),
                defer_sync=True,
            ).make_participants()
        tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=BAR_TMEM_ALLOC, num_threads=R.n_tmem_users
        )
        tmem = cutlass.memory.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=tmem_alloc_barrier,
            allocator_warp_id=R.correction_warps[0],
            is_two_cta=False,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
        )
        pipeline_init_arrive(is_relaxed=True)

        # ---- smem views: the MMA's (library layouts) and the producer's (page slabs) of the same bytes
        sQ = storage.sQ.get_tensor(q_smem_layout.outer, swizzle=q_smem_layout.inner)
        sQ_view = storage.sQ.get_tensor(
            q_view_layout.outer, swizzle=q_view_layout.inner
        )
        sQ_rep_view = storage.sQ.get_tensor(
            q_view_rep_layout.outer, swizzle=q_view_rep_layout.inner
        )
        sK = storage.sKV.get_tensor(k_smem_layout.outer, swizzle=k_smem_layout.inner)
        sV = storage.sKV.get_tensor(v_smem_layout.outer, swizzle=v_smem_layout.inner)
        sKV_view = storage.sKV.get_tensor(
            ring_view_layout.outer, swizzle=ring_view_layout.inner
        )
        sKV_flat = storage.sKV.get_tensor(
            cute.make_layout((st.n_slots * st.kv_slot_elems,))
        )
        sKV_u32 = cute.make_tensor(
            cute.recast_ptr(sKV_flat.iterator, dtype=cutlass.Uint32),
            cute.make_layout((st.n_slots * st.kv_slot_elems // 2,)),
        )  # the ring as 32-bit words (the conversion stage's store view)
        s_alpha = storage.s_alpha.get_tensor(
            cute.make_layout((st.stats_slots, Q_ROWS))
        )  # softmax -> correction: alpha (early)
        s_m = storage.s_m.get_tensor(
            cute.make_layout((st.stats_slots, Q_ROWS))
        )  # ... m' and the slices' row-sum partials (late)
        s_r = storage.s_r.get_tensor(
            cute.make_layout((st.stats_slots, st.r_slices, Q_ROWS))
        )
        s_p_all = storage.s_p.get_tensor(
            cute.make_layout((st.n_wg, 3, 32, 16) if st.rep_ok else (1, 1, 1, 4))
        )  # per warpgroup: the P slices of its warps 1..3 (a stub without the replicated placement)
        s_mx = storage.s_mx.get_tensor(
            cute.make_layout((2, st.n_slices, Q_ROWS))
        )  # the key slices' row-maximum partials, exchanged between the softmax warpgroups (two tile parities)
        # the token-head-scale kernels' side ring: entry e holds the T key scales / value scales of one tile (convert.py)
        sf_layout = cute.make_layout((st.T, st.sf_stages) if st.th else (4, 1))
        s_ks = storage.s_ks.get_tensor(sf_layout)
        s_vs = storage.s_vs.get_tensor(sf_layout)
        qk_thr_mma = qk_tiled_mma.get_slice(0)
        qks_thr_mma = qks_tiled_mma.get_slice(0)
        pv_thr_mma = pv_tiled_mma.get_slice(0)
        tSrQ = qks_thr_mma.make_fragment_A(sQ)  # (MMA, MMA_M, MMA_K, Q_STAGE)
        tSrK = qks_thr_mma.make_fragment_B(
            sK
        )  # (MMA, MMA_N, MMA_K, SLOT): one ring slot of K
        tOrV = pv_thr_mma.make_fragment_B(
            sV
        )  # (MMA, MMA_N, MMA_K, SLOT): one ring slot of V (K = slot_keys)
        pipeline_init_wait()
        # programmatic dependent launch: every working role issues griddepcontrol.launch_dependents AFTER its unit walk, so
        # the fixup kernel's blocks are scheduled only when the grid's last CTAs drain (its griddepcontrol.wait still orders every
        # workspace read behind the whole grid). Issued at the kernel start, the blocks sat resident on the SMs of early-retired CTAs
        # while the persistent walk still needed them: slower at every multi-wave fold.

        # the split placement's run boxes: the per-pool atoms and the ring as they address it (producer.issue_slot_runs)
        st.run_tma = ((atom_k_run, tK_run), (atom_v_run, tV_run))
        st.ring_run = storage.sKV.get_tensor(
            run_view_layout.outer, swizzle=run_view_layout.inner
        )
        # ---- roles: every role walks the same units in the same order (u = bidx, bidx + grid, ...)
        if cutlass.const_expr(st.lowbit):
            # the load warp: Q, then the raw K / V bytes of the unit's tiles into the staging buffer, by TMA; the conversion warps: the
            # staged bytes into the ring, every thread of the stage running the same slot sequence
            sRaw_view = storage.sRaw.get_tensor(
                cute.make_layout(st.raw_view_shape, stride=st.raw_view_stride)
            )
            sRaw = storage.sRaw.get_tensor(
                cute.make_layout((st.raw_stages * st.raw_stage_bytes,))
            )
            sSide = storage.s_side.get_tensor(cute.make_layout((st.raw_side_words,)))
            if warp_idx == R.load_warp:
                cute.arch.setmaxregister_decrease(R.regs_load)
                tidx, _, _ = cute.arch.thread_idx()
                for u in range(first, num_units, walk):
                    q_prod = load_q_unit(
                        st,
                        atom_q,
                        tQ,
                        atom_q_rep,
                        tQr,
                        sQ_view,
                        sQ_rep_view,
                        q_prod,
                        mDesc[(u, F_QBASE)] + mDesc[(u, F_QTOK0)],
                        mDesc[(u, F_KVHEAD)],
                        mDesc[(u, F_ROWS)],
                    )
                    raw_prod = stage_unit(
                        st,
                        raw_prod,
                        atom_k,
                        tK,
                        atom_v,
                        tV,
                        sRaw_view,
                        tKsf,
                        tVsf,
                        sSide,
                        mKvIndptr,
                        mKvIndices,
                        mDesc[(u, F_REQ)],
                        mDesc[(u, F_KVHEAD)],
                        mDesc[(u, F_TILE_LO)],
                        mDesc[(u, F_TILE_HI)],
                        tidx % 32,
                    )
                q_prod.tail()
                cute.arch.griddepcontrol_launch_dependents()
            if warp_idx >= R.convert_warps[0]:
                cute.arch.setmaxregister_decrease(R.regs_convert)
                tidx, _, _ = cute.arch.thread_idx()
                ctid = tidx - 32 * R.convert_warps[0]
                seq = Int32(0)
                for u in range(first, num_units, walk):
                    kv_prod, raw_cons = convert_unit(
                        st,
                        kv_prod,
                        raw_cons,
                        tKsf,
                        tVsf,
                        sKV_u32,
                        sRaw,
                        sSide,
                        mKvIndptr,
                        mDesc[(u, F_REQ)],
                        mDesc[(u, F_KVHEAD)],
                        mDesc[(u, F_TILE_LO)],
                        mDesc[(u, F_TILE_HI)],
                        ctid,
                        mKvIndices,
                        s_ks,
                        s_vs,
                        seq,
                    )
                    seq = seq + mDesc[(u, F_TILE_HI)] - mDesc[(u, F_TILE_LO)]
                kv_prod.tail()
                cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(not st.lowbit):
            if warp_idx == R.load_warp:
                cute.arch.setmaxregister_decrease(R.regs_other)
                load_units(
                    st,
                    atom_q,
                    tQ,
                    atom_q_rep,
                    tQr,
                    atom_k,
                    tK,
                    atom_v,
                    tV,
                    sQ_view,
                    sQ_rep_view,
                    sKV_view,
                    q_prod,
                    kv_prod,
                    mKvIndptr,
                    mKvIndices,
                    mDesc,
                    first,
                    num_units,
                    walk,
                    0,
                )
                cute.arch.griddepcontrol_launch_dependents()
        if warp_idx == R.mma_warp:
            cute.arch.setmaxregister_decrease(R.regs_other)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(ACC_DTYPE)
            tStS, tOtOc, tOtOm, tOrP = tmem_views(
                st, qk_thr_mma, pv_thr_mma, p_tmem_layout, tmem_ptr
            )
            # the S accumulator per ring slot of K: the whole S (one slot per tile; two 64-column halves with half-tile slots); stage 0
            # (a tile's stage adds stage * tmem_s_stride columns: mma.py)
            ss_shape = qks_thr_mma.partition_shape_C((Q_ROWS, st.slot_keys))
            ss_layout = qks_thr_mma.make_fragment_C(ss_shape).layout
            tStS_slots = tuple(
                cute.make_tensor(tmem_ptr + st.tmem_s + sl * st.slot_keys, ss_layout)
                for sl in range(st.slots_per_tile)
            )
            qk_low = canon.BlockedFold(
                "dstep", st.d_steps
            )  # one block of D/16 steps, reset on the first
            pv_low = canon.BlockedFold(
                "kstep", st.k_steps
            )  # blocks = the tiles of a chunk, reset on the chunk's first step
            if cutlass.const_expr(st.q2):
                s_prod_b, _ = s_pipe.make_participants()
                _, p_cons_b = p_pipe.make_participants()
                s_prod_b.advance(1)  # Q tile B's S / P stage is stage 1
                p_cons_b.advance(1)
                tOtOc_b = cute.make_tensor(
                    tOtOc.iterator + st.tmem_q2_stride, tOtOc.layout
                )
                for u in range(first, num_units, walk):
                    ua = 2 * u
                    ub = ua + 1
                    # Q tile A's first key: under the causal mode B is the same request's later tokens (pair_units), so its window
                    # starts later; under the modes whose keys are data B's rows may see earlier keys, so the pair's is the smaller
                    key_lo = unit_first_key(st, mDesc, ua, window_left)
                    if cutlass.const_expr(st.keys_are_data):
                        if mDesc[(ub, F_KEY_LO)] < key_lo:
                            key_lo = mDesc[(ub, F_KEY_LO)]
                    (
                        q_cons,
                        kv_cons,
                        s_prod,
                        s_prod_b,
                        p_cons,
                        p_cons_b,
                        o_prod,
                        o_prod_b,
                        qks_tiled_mma,
                        pv_tiled_mma,
                    ) = mma_loop_q2(
                        st,
                        qks_tiled_mma,
                        pv_tiled_mma,
                        qk_low,
                        pv_low,
                        tStS_slots[0],
                        tOtOc,
                        tOtOc_b,
                        tOrP,
                        tmem_ptr,
                        tSrQ,
                        tSrK,
                        tOrV,
                        sKV_flat,
                        q_cons,
                        kv_cons,
                        s_prod,
                        s_prod_b,
                        p_cons,
                        p_cons_b,
                        o_prod,
                        o_prod_b,
                        mDesc[(ua, F_TILE_LO)],
                        mDesc[(ua, F_TILE_HI)],
                        mDesc[(ub, F_TILE_LO)],
                        mDesc[(ub, F_TILE_HI)],
                        key_lo,
                        mDesc[(ua, F_KVLEN)],
                    )
            if cutlass.const_expr(not st.q2):
                for u in range(first, num_units, walk):
                    (
                        q_cons,
                        kv_cons,
                        s_prod,
                        p_cons,
                        o_prod,
                        qks_tiled_mma,
                        pv_tiled_mma,
                    ) = mma_loop(
                        st,
                        qks_tiled_mma,
                        pv_tiled_mma,
                        qk_low,
                        pv_low,
                        tStS_slots,
                        tOtOc,
                        tOrP,
                        tmem_ptr,
                        tSrQ,
                        tSrK,
                        tOrV,
                        sKV_flat,
                        q_cons,
                        kv_cons,
                        s_prod,
                        p_cons,
                        o_prod,
                        mDesc[(u, F_TILE_LO)],
                        mDesc[(u, F_TILE_HI)],
                        unit_first_key(st, mDesc, u, window_left),
                        mDesc[(u, F_KVLEN)],
                    )
            cute.arch.griddepcontrol_launch_dependents()
        if (
            warp_idx < R.correction_warps[0]
        ):  # the softmax warpgroups: one code copy, warpgroup k = key slice k (dynamic)
            k = cute.arch.make_warp_uniform(warp_idx // 4)
            if cutlass.const_expr(R.regs_softmax > R.regs_launch):
                cute.arch.setmaxregister_increase(R.regs_softmax)
            else:
                cute.arch.setmaxregister_decrease(R.regs_softmax)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(ACC_DTYPE)
            tStS, tOtOc, tOtOm, tOrP = tmem_views(
                st, qk_thr_mma, pv_thr_mma, p_tmem_layout, tmem_ptr
            )
            if cutlass.const_expr(st.q2):
                # pairing: warpgroup k owns Q tile k -- S / P stage k and stats entries 2k, 2k + 1 of every four (it skips the other's)
                s_cons.advance(k)
                p_prod.advance(k)
                stats_prod.advance(2 * k)
                for u in range(first, num_units, walk):
                    uk = 2 * u + k
                    vis_row = Int32(0)
                    vis_table = mDesc
                    if cutlass.const_expr(st.keys_are_data):
                        vis_row = mDesc[(uk, F_VIS)]
                        vis_table = mSink
                    s_cons, p_prod, stats_prod = softmax_loop(
                        st,
                        k,
                        qk_thr_mma,
                        tStS,
                        s_cons,
                        p_prod,
                        stats_prod,
                        s_alpha,
                        s_m,
                        s_r,
                        s_p_all,
                        s_mx,
                        c,
                        nc,
                        window_left,
                        mDesc[(uk, F_ROWS)],
                        mDesc[(uk, F_QTOK0)],
                        mDesc[(uk, F_KVLEN)],
                        mDesc[(uk, F_QLEN)],
                        mDesc[(uk, F_TILE_LO)],
                        mDesc[(uk, F_TILE_HI)],
                        vis_table,
                        vis_row,
                        s_ks,
                        s_vs,
                        Int32(0),
                    )
            if cutlass.const_expr(not st.q2):
                seq = Int32(0)
                for u in range(first, num_units, walk):
                    vis_row = Int32(0)
                    vis_table = mDesc
                    if cutlass.const_expr(st.keys_are_data):
                        vis_row = mDesc[(u, F_VIS)]
                        vis_table = mSink
                    s_cons, p_prod, stats_prod = softmax_loop(
                        st,
                        k,
                        qk_thr_mma,
                        tStS,
                        s_cons,
                        p_prod,
                        stats_prod,
                        s_alpha,
                        s_m,
                        s_r,
                        s_p_all,
                        s_mx,
                        c,
                        nc,
                        window_left,
                        mDesc[(u, F_ROWS)],
                        mDesc[(u, F_QTOK0)],
                        mDesc[(u, F_KVLEN)],
                        mDesc[(u, F_QLEN)],
                        mDesc[(u, F_TILE_LO)],
                        mDesc[(u, F_TILE_HI)],
                        vis_table,
                        vis_row,
                        s_ks,
                        s_vs,
                        seq,
                    )
                    seq = seq + mDesc[(u, F_TILE_HI)] - mDesc[(u, F_TILE_LO)]
            # Paired groups skip one another's P stages. Each group only
            # waits for the last release of its own stage.
            if cutlass.const_expr(st.q2):
                p_prod.acquire()
            else:
                p_prod.tail()
            cute.arch.griddepcontrol_launch_dependents()
        if warp_idx >= R.correction_warps[0] and warp_idx < R.mma_warp:
            if cutlass.const_expr(R.regs_correction > R.regs_launch):
                cute.arch.setmaxregister_increase(R.regs_correction)
            else:
                cute.arch.setmaxregister_decrease(R.regs_correction)
            tmem.allocate(TMEM_COLS)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(ACC_DTYPE)
            tStS, tOtOc, tOtOm, tOrP = tmem_views(
                st, qk_thr_mma, pv_thr_mma, p_tmem_layout, tmem_ptr
            )
            s_fold = storage.s_fold
            if cutlass.const_expr(st.q2):
                _, stats_cons_b = stats_pipe.make_participants()
                stats_cons_b.advance(2)  # Q tile B's stats entries: 2, 3 of every four
                for u in range(first, num_units, walk):
                    ua = 2 * u
                    ub = ua + 1
                    o_cons, o_cons_b, stats_cons, stats_cons_b = correction_loop_q2(
                        st,
                        pv_thr_mma,
                        tOtOc,
                        storage.sOm.get_tensor(
                            cute.make_layout((st.n_q * Q_ROWS * st.D,))
                        ),
                        o_cons,
                        o_cons_b,
                        stats_cons,
                        stats_cons_b,
                        s_alpha,
                        s_m,
                        s_r,
                        mO,
                        mWs,
                        c,
                        nc,
                        vs,
                        Hq,
                        mDesc[(ua, F_QBASE)],
                        mDesc[(ua, F_KVHEAD)],
                        mDesc[(ua, F_ROWS)],
                        mDesc[(ua, F_QTOK0)],
                        mDesc[(ua, F_CHUNK_LO)],
                        mDesc[(ua, F_CHUNK_HI)],
                        mDesc[(ua, F_TILE_LO)],
                        mDesc[(ua, F_TILE_HI)],
                        mDesc[(ua, F_MODE)],
                        mDesc[(ua, F_SLOT)],
                        mDesc[(ub, F_ROWS)],
                        mDesc[(ub, F_QTOK0)],
                        mDesc[(ub, F_CHUNK_LO)],
                        mDesc[(ub, F_CHUNK_HI)],
                        mDesc[(ub, F_TILE_LO)],
                        mDesc[(ub, F_TILE_HI)],
                        mDesc[(ub, F_MODE)],
                        mDesc[(ub, F_SLOT)],
                        mLse,
                        mSink,
                        lse_mode,
                    )
                    fold_group(
                        st,
                        mWs,
                        mO,
                        mGroups,
                        mCounters,
                        s_fold,
                        mDesc[(ua, F_GROUP)],
                        c,
                        nc,
                        vs,
                        window_left,
                        Hq,
                        mLse,
                        mSink,
                        lse_mode,
                    )
                    if mDesc[(ub, F_TILE_HI)] > mDesc[(ub, F_TILE_LO)]:
                        fold_group(
                            st,
                            mWs,
                            mO,
                            mGroups,
                            mCounters,
                            s_fold,
                            mDesc[(ub, F_GROUP)],
                            c,
                            nc,
                            vs,
                            window_left,
                            Hq,
                            mLse,
                            mSink,
                            lse_mode,
                        )
            if cutlass.const_expr(not st.q2):
                for u in range(first, num_units, walk):
                    o_cons, stats_cons = correction_loop(
                        st,
                        pv_thr_mma,
                        tOtOc,
                        tOtOm,
                        o_cons,
                        stats_cons,
                        s_alpha,
                        s_m,
                        s_r,
                        mO,
                        mWs,
                        mScratch,
                        bidx,
                        c,
                        nc,
                        vs,
                        mDesc[(u, F_ROWS)],
                        mDesc[(u, F_QBASE)],
                        mDesc[(u, F_QTOK0)],
                        Hq,
                        mDesc[(u, F_KVHEAD)],
                        mDesc[(u, F_CHUNK_LO)],
                        mDesc[(u, F_CHUNK_HI)],
                        mDesc[(u, F_TILE_LO)],
                        mDesc[(u, F_TILE_HI)],
                        mDesc[(u, F_MODE)],
                        mDesc[(u, F_SLOT)],
                        mLse,
                        mSink,
                        lse_mode,
                    )
                    fold_group(
                        st,
                        mWs,
                        mO,
                        mGroups,
                        mCounters,
                        s_fold,
                        mDesc[(u, F_GROUP)],
                        c,
                        nc,
                        vs,
                        window_left,
                        Hq,
                        mLse,
                        mSink,
                        lse_mode,
                    )
            cute.arch.griddepcontrol_launch_dependents()
            tmem.relinquish_alloc_permit()
            pipeline.NamedBarrier(
                barrier_id=BAR_CORRECTION, num_threads=128
            ).arrive_and_wait()
            tmem.free(tmem_ptr)
        if cutlass.const_expr(not st.lowbit):
            if warp_idx >= R.empty_warps[0]:
                cute.arch.setmaxregister_decrease(R.regs_other)
                if cutlass.const_expr(st.kv_warps > 1):
                    # the split placement's other issuing warps: the same K / V slots in the same order, their share of each slot's boxes
                    for k in cutlass.range_constexpr(st.kv_warps - 1):
                        if warp_idx == R.empty_warps[k]:
                            load_units(
                                st,
                                atom_q,
                                tQ,
                                atom_q_rep,
                                tQr,
                                atom_k,
                                tK,
                                atom_v,
                                tV,
                                sQ_view,
                                sQ_rep_view,
                                sKV_view,
                                q_prod,
                                kv_prod,
                                mKvIndptr,
                                mKvIndices,
                                mDesc,
                                first,
                                num_units,
                                walk,
                                k + 1,
                            )
                    cute.arch.griddepcontrol_launch_dependents()
