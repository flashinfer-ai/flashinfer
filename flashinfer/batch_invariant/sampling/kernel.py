# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""The ``lse.row`` CuTe-DSL kernel: one CTA group per row, two canonical passes (max, sum) driven by the canon engine,
then the requested outputs.

The reductions are not written here: the kernel builds the two :class:`canon.Plan` objects from the config's placement,
loads leaves through ``canon.init_state`` and runs ``canon.run`` with a hardware :class:`canon.Peers` (shuffles, smem
exchange, distributed-shared-memory exchange for the cluster members). The chains around them (``spec.shifted / weight
/ prob / lse_nat / logp``) are the spec's own functions on the ``CuteF32`` backend. Kernel-specific is the plumbing
only: tiled copies, predicates, the ``-inf`` fill of absent elements, the staging of the fragments between the passes.

The vocabulary ``N`` is a *runtime* argument: a kernel is compiled per ``Kp`` bucket (``padded_blocks(N)``) and serves
every ``N`` of the bucket. Elements beyond ``N`` read as ``-inf`` (the fragments are filled before the predicated
loads), the identity of both trees (``spec`` digits' ``identity_note``), so the bucket kernel computes the spec of
every ``N`` it serves. A temperature is either one host-computed ``c`` (scalar / none) or a per-row tensor, from which
the kernel forms ``c = div(LOG2E, T_row)`` with the same ``div.rn``.
"""

from __future__ import annotations

import functools

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import arith, llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from .. import canon, jit
from .cute_ext import CuteF32
from .schedule import (
    BLOCK,
    LANES,
    MIX_MAX,
    V,
    LSEConfig,
    group_blocks,
    grouped_placement,
    mix_pieces,
    vec_pieces,
)
from .spec import (
    Mode,
    inv_sum,
    lg2,
    logp,
    lse_nat,
    max_reduction,
    prob,
    scale,
    shifted,
    sum_reduction,
)

NEG_INF = float("-inf")
NAN = float("nan")
LSE_MODULE = (
    "batch_invariant_sampling_lse"  # the on-disk cache module of every lse.row kernel
)


@cute.jit
def _predicate(tXcX: cute.Tensor, M: Int64, N: Int32) -> cute.Tensor:
    """Per-vector predicate: (row, col) < (M, N)."""
    tXpX = cute.make_rmem_tensor(
        cute.make_layout(
            (
                cute.size(tXcX, mode=[0, 1]),
                cute.size(tXcX, mode=[1]),
                cute.size(tXcX, mode=[2]),
            ),
            stride=(cute.size(tXcX, mode=[2]), 0, 1),
        ),
        cutlass.Boolean,
    )
    for rest_v in cutlass.range_constexpr(tXpX.shape[0]):
        for rest_k in cutlass.range_constexpr(tXpX.shape[2]):
            tXpX[rest_v, 0, rest_k] = cute.elem_less(
                tXcX[(0, rest_v), 0, rest_k], (M, N)
            )
    return tXpX


@cute.jit
def _predicate_cols(
    tXcX: cute.Tensor, row_ok, lim: Int32, vec: cutlass.Constexpr
) -> cute.Tensor:
    """The per-vector predicate of one block from two per-thread scalars: ``row_ok`` (the thread's row is within ``M``) and
    ``lim = N - col0`` (``col0`` the column of the thread's first element of the block). Vector ``v`` covers the columns
    ``col0 + v vec .. col0 + v vec + vec - 1`` and is present when ``v vec < lim``: ``N`` is a multiple of ``vec`` (the API's
    vector rule), so a vector is wholly present or wholly absent, and the value is :func:`_predicate`'s ``(row, col) < (M, N)``
    of the vector's first element, bit for bit. One compare against an immediate per vector instead of the 64-bit row compare,
    the column compare and the coordinate arithmetic per vector (the vector-width-1 members of the odd vocabularies spent half
    their instructions there)."""
    tXpX = cute.make_rmem_tensor(
        cute.make_layout(
            (
                cute.size(tXcX, mode=[0, 1]),
                cute.size(tXcX, mode=[1]),
                cute.size(tXcX, mode=[2]),
            ),
            stride=(cute.size(tXcX, mode=[2]), 0, 1),
        ),
        cutlass.Boolean,
    )
    for rest_v in cutlass.range_constexpr(tXpX.shape[0]):
        for rest_k in cutlass.range_constexpr(tXpX.shape[2]):
            tXpX[rest_v, 0, rest_k] = row_ok & (lim > rest_v * vec)
    return tXpX


def _select(cond, a, b):
    """``cond ? a : b`` on two values of one numeric type (``selp``; no arithmetic)."""
    ty = type(a)
    return ty(arith.select(cond.ir_value(), ty(a).ir_value(), ty(b).ir_value()))


@dsl_user_op
def _map_shared_rank(
    smem_ptr: cute.Pointer, peer_rank: Int32, *, loc=None, ip=None
) -> Int32:
    """``mapa.shared::cluster``: the address of ``smem_ptr`` in the peer CTA's shared memory (a move of bits)."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [smem_ptr.toint(loc=loc, ip=ip).ir_value(), peer_rank.ir_value()],
            "mapa.shared::cluster.u32 $0, $1, $2;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def _ld_shared_cluster_f32(addr: Int32, *, loc=None, ip=None) -> Float32:
    """``ld.shared::cluster.f32``: one fp32 from a peer CTA's shared memory (bits move; no arithmetic). Marked as having
    side effects so it is never hoisted above the cluster barrier that publishes the value."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int32(addr).ir_value(loc=loc, ip=ip)],
            "ld.shared::cluster.f32 $0, [$1];",
            "=f,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


def _tiled_copy(mT, bits, tv_layout, tiler_mn, vtid):
    atom = cute.make_copy_atom(
        cute.nvgpu.CopyUniversalOp(), mT.element_type, num_bits_per_copy=bits
    )
    return cute.make_tiled_copy(atom, tv_layout, tiler_mn).get_slice(vtid), atom


def _piece_atom(dtype, n):
    return cute.make_copy_atom(
        cute.nvgpu.CopyUniversalOp(), dtype, num_bits_per_copy=n * dtype.width
    )


def _piece_load(gX, dtype, pieces):
    """Plain Python (traced): the thread's ``V`` elements of one block of a FULL group, loaded piece by piece from the address
    of the thread's run -- ``pieces`` are ``(offset, elements)``, each aligned at its own address (``vec_pieces`` of an
    aligned member, ``mix_pieces`` of a narrow-vector member's row class). No predicate, no fill."""
    eb = dtype.width // 8
    addr = gX.iterator.toint()
    vals = [None] * V
    for off, n in pieces:
        src = cute.make_tensor(
            cute.make_ptr(
                dtype, addr + off * eb, cute.AddressSpace.gmem, assumed_align=n * eb
            ),
            cute.make_layout(n),
        )
        f = cute.make_rmem_tensor(cute.make_layout(n), dtype)
        cute.copy(_piece_atom(dtype, n), src, f)
        for i in range(n):
            vals[off + i] = f[i]
    return vals


def _piece_store(gY, dtype, pieces, ys):
    """Plain Python (traced): the thread's ``V`` outputs of one block of a full group, stored piece by piece."""
    eb = dtype.width // 8
    addr = gY.iterator.toint()
    for off, n in pieces:
        dst = cute.make_tensor(
            cute.make_ptr(
                dtype, addr + off * eb, cute.AddressSpace.gmem, assumed_align=n * eb
            ),
            cute.make_layout(n),
        )
        f = cute.make_rmem_tensor(cute.make_layout(n), dtype)
        for i in range(n):
            f[i] = ys[off + i]
        cute.copy(_piece_atom(dtype, n), f, dst)


class _RowLoader:
    """``canon.init_state`` leaf loader for both passes. Serves the fp32 logit of an element out of per-block fragments
    (loaded the first time a key touches a block; cleared between blocks unless the config keeps registers). Absent
    elements (beyond ``N``, or rows beyond ``M``) read ``-inf``: the fragment is filled with it before the predicated
    load, which skips the predicated-off vectors."""

    MAX_INFLIGHT = 8  # cp.async per thread kept pending (two commit groups); bounds issue burstiness

    def __init__(
        self,
        k,
        plan,
        coords,
        mX,
        idX,
        tiler_mn,
        rg,
        M,
        N,
        thr_x,
        atom_x,
        smem_x=None,
        thr_async=None,
        atom_async=None,
        cta_base=None,
        row_ok=None,
    ):
        self.k, self.plan, self.coords = k, plan, coords
        self.mX, self.idX, self.tiler_mn, self.rg, self.M, self.N = (
            mX,
            idX,
            tiler_mn,
            rg,
            M,
            N,
        )
        self.thr_x, self.atom_x = thr_x, atom_x
        self.smem_x, self.thr_async, self.atom_async, self.cta_base = (
            smem_x,
            thr_async,
            atom_async,
            cta_base,
        )
        self._staged = False
        self.ri_elem = plan.reg_index("elem")
        self.ri_block = plan.reg_index("block")
        self.frags = {}
        self.nm = self.c = None
        # with the thread's row flag the per-vector predicates take the cheap form (:func:`_predicate_cols`); without it (the
        # draw / support kernels, whose tile rows are gathered) the coordinate form (:func:`_predicate`)
        self.row_ok = row_ok
        # the group form (:func:`_grp_partial`): `grp` is the group's index in the thread's share (a device value: the block
        # digit's second register factor), `nblk` the blocks of one group, `pieces` the (offset, elements) pieces a FULL
        # group's blocks are loaded through (no predicate, no fill)
        self.grp = None
        self.ri_group = plan.reg_index("block", 1)
        self.nblk = k.kpw
        self.pieces = None

    def predicate(self, kk, tXcX, vec=None):
        """The per-vector predicate of this thread's vectors of block ``kk`` (``tXcX`` the thread's partition of the block's
        coordinates; ``vec`` the copy's vector width, the loader's by default)."""
        if self.row_ok is None:
            return _predicate(tXcX, self.M, self.N)
        lim = self.N - (self.k_global(kk) * BLOCK + self.coords["lane"] * V)
        return _predicate_cols(
            tXcX, self.row_ok, lim, vec if vec is not None else self.k.vec
        )

    def key_for_block(self, kk):
        key = [0] * self.plan.n_reg
        if self.ri_block is not None:  # Kp == W: the block digit has no register factor
            key[self.ri_block] = kk
        if self.grp is not None:
            key[self.ri_group] = self.grp
        return tuple(key)

    def k_global(self, kk):
        return self.plan.digit_value("block", self.coords, self.key_for_block(kk))

    def _stage_all(self):
        """cp.async every block of this warp's share into the CTA's tile (predicated-off vectors are zero-filled by the
        hardware; they read as ``-inf`` through :meth:`x`), at most MAX_INFLIGHT copies per thread pending."""
        n = self.k.kpw
        per_op = V // self.k.vec
        ops_per_group = max(1, (self.MAX_INFLIGHT // 2) // per_op)
        pending_ops, groups = 0, 0
        for kk in range(n):
            kg = self.k_global(kk)
            cX = cute.local_tile(self.idX, self.tiler_mn, (self.rg, kg))
            pred = self.predicate(kk, self.thr_async.partition_S(cX))
            gT = self.thr_async.partition_S(
                cute.local_tile(self.mX, self.tiler_mn, (self.rg, kg))
            )
            dT = self.thr_async.partition_D(
                cute.local_tile(self.smem_x, self.tiler_mn, (0, kg - self.cta_base))
            )
            cute.copy(self.atom_async, gT, dT, pred=pred)
            pending_ops += 1
            if pending_ops == ops_per_group:
                cute.arch.cp_async_commit_group()
                groups += 1
                pending_ops = 0
                if groups >= 2:
                    cute.arch.cp_async_wait_group(1)
        if pending_ops:
            cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
        self._staged = True

    def block(self, kk):
        if kk not in self.frags:
            if not self.k.cfg.keep_regs:
                self.frags.clear()
            # a group of the group form issues the loads of all its blocks back to back; every other form loads block by block
            last = self.nblk if self.grp is not None else kk + 1
            for j in range(kk, last):
                self.frags[j] = self._load_block(j)
        return self.frags[kk]

    def _load_block(self, kk):
        kg = self.k_global(kk)
        cX = cute.local_tile(self.idX, self.tiler_mn, (self.rg, kg))
        if self.k.cfg.stage == "smem":
            if not self._staged:
                self._stage_all()
            pred = self.predicate(kk, self.thr_async.partition_S(cX))
            gT = self.thr_async.partition_S(
                cute.local_tile(self.mX, self.tiler_mn, (self.rg, kg))
            )
            dT = self.thr_async.partition_D(
                cute.local_tile(self.smem_x, self.tiler_mn, (0, kg - self.cta_base))
            )
            fx = cute.make_fragment_like(gT)
            cute.autovec_copy(dT, fx)
        elif (
            self.pieces is not None
        ):  # a full group: aligned pieces, no predicate and no fill
            pred = None
            fx = _piece_load(
                self.thr_x.partition_S(
                    cute.local_tile(self.mX, self.tiler_mn, (self.rg, kg))
                ),
                self.mX.element_type,
                self.pieces,
            )
        else:
            pred = self.predicate(kk, self.thr_x.partition_S(cX))
            gX = self.thr_x.partition_S(
                cute.local_tile(self.mX, self.tiler_mn, (self.rg, kg))
            )
            fx = cute.make_fragment_like(gX)
            fx.fill(self.mX.element_type(NEG_INF))
            cute.copy(self.atom_x, gX, fx, pred=pred)
        return pred, fx

    def x(self, kk, e):
        """The fp32 logit of element ``e`` of block ``kk`` (exact widening of a 16-bit input); an absent element is ``-inf``
        (the register path fills its fragments before the predicated load; the staged path selects on the predicate)."""
        pred, fx = self.block(kk)
        v = fx[e].to(Float32)
        if self.k.cfg.stage == "smem":
            return _select(pred[e // self.k.vec, 0, 0], v, Float32(NEG_INF))
        return v

    def max_leaf(self, key):
        return self.x(
            key[self.ri_block] if self.ri_block is not None else 0, key[self.ri_elem]
        )

    def sum_leaf(self, key):
        fp = CuteF32
        x = self.max_leaf(key)
        return fp.ex2(shifted(fp, x, self.nm, self.c))


class _CutePeers(canon.Peers):
    """The hardware peers of one thread: lane shuffles, the cross-warp exchange through this CTA's shared memory and,
    for the cluster members, the cross-CTA exchange through distributed shared memory (every CTA writes its per-lane
    partials to its own ``cbuf``, a cluster barrier (release / acquire) publishes them, every thread reads the
    siblings' ``cbuf`` through ``mapa`` and combines them in factor order)."""

    def __init__(
        self,
        xbuf,
        group,
        warp_id,
        lane_id,
        cbuf=None,
        cta_rank=None,
        c_live=None,
        c_min=0,
    ):
        self.xbuf, self.group, self.warp_id, self.lane_id = (
            xbuf,
            group,
            warp_id,
            lane_id,
        )
        self.cbuf, self.cta_rank = cbuf, cta_rank
        # the cluster's live CTAs (a device value; ranks below `c_min` always exist) and the running pass's identity: a
        # sibling that was not launched (it owns only blocks beyond N) contributes the combine's identity
        self.c_live, self.c_min, self.ident = c_live, c_min, None
        self.n_exchanges = 0
        self.n_cluster_exchanges = 0

    def shuffle_xor(self, key, value, mask):
        if value is None:
            return None
        return cute.arch.shuffle_sync_bfly(value, offset=mask)

    def exchange(self, step, state):
        if step.level == "cta":
            return self._exchange_cluster(step, state)
        keys = [k for k, v in state.items() if v is not None]
        if self.n_exchanges:
            cute.arch.barrier()  # previous readers must finish before we overwrite
        for e, k in enumerate(keys):
            self.xbuf[self.group, e, self.warp_id, self.lane_id] = state[k]
        cute.arch.barrier()
        self.n_exchanges += 1
        if step.warp_stride == 1 and step.radix == step.warp_total:
            sib_ids = list(range(step.radix))
        else:
            my = (self.warp_id // step.warp_stride) % step.radix
            sib_ids = [
                self.warp_id + (s - my) * step.warp_stride for s in range(step.radix)
            ]
        out = {k: [None] * step.radix for k in state}
        for e, k in enumerate(keys):
            out[k] = [self.xbuf[self.group, e, sid, self.lane_id] for sid in sib_ids]
        return out

    def _exchange_cluster(self, step, state):
        keys = [k for k, v in state.items() if v is not None]
        if self.n_cluster_exchanges:
            cute.arch.cluster_arrive()  # the peers' readers of the previous exchange must finish before we overwrite
            cute.arch.cluster_wait()
        for e, k in enumerate(keys):
            self.cbuf[self.group, e, self.lane_id] = state[k]
        cute.arch.cluster_arrive()  # release: our partials are visible to the cluster ...
        cute.arch.cluster_wait()  # ... acquire: and the peers' partials to us
        self.n_cluster_exchanges += 1
        if step.warp_stride == 1 and step.radix == step.warp_total:
            sib_ids = list(range(step.radix))
        else:
            my = (self.cta_rank // step.warp_stride) % step.radix
            sib_ids = [
                self.cta_rank + (s - my) * step.warp_stride for s in range(step.radix)
            ]
        # a sibling rank at or beyond the live count was not launched: read rank 0 instead (it always exists) and take the
        # identity -- exactly the partial a CTA of absent leaves publishes (max: -inf; sum: +0)
        assert self.c_live is None or all(isinstance(sid, int) for sid in sib_ids), (
            "the live-CTA launch needs the one-factor cluster step"
        )
        maybe = [self.c_live is not None and sid >= self.c_min for sid in sib_ids]
        present = [
            (Int32(sid) < self.c_live) if mb else None
            for sid, mb in zip(sib_ids, maybe, strict=True)
        ]
        bases = [
            _map_shared_rank(
                self.cbuf.iterator,
                _select(pr, Int32(sid), Int32(0)) if mb else Int32(sid),
            )
            for sid, mb, pr in zip(sib_ids, maybe, present, strict=True)
        ]
        out = {k: [None] * step.radix for k in state}
        for e, k in enumerate(keys):
            off = cute.crd2idx((self.group, e, self.lane_id), self.cbuf.layout) * 4
            out[k] = [
                _select(pr, _ld_shared_cluster_f32(b + off), Float32(self.ident))
                if mb
                else _ld_shared_cluster_f32(b + off)
                for b, mb, pr in zip(bases, maybe, present, strict=True)
            ]
        return out

    def finish(self):
        """No CTA leaves while a peer may still read its ``cbuf``."""
        if self.n_cluster_exchanges:
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()


# PDL is a runtime launch argument of every kernel (2026-11-18): the `griddepcontrol` instructions are always emitted and inert
# without the attribute. The temperature form STAYS a compile-time variant: folded as a runtime select, the plain kernels
# inherited the per-row variant's cost (the host scale is a constant-bank operand in the plain kernel; the folded form loads the
# dummy temperature and divides on the critical path before the sweep): +2-12 % on the plain softmax / log_probs cells on Rubin.


def _n_reg_steps(plan) -> int:
    """The plan's leading register-level steps (the elem fold and the thread's block factor): what a thread computes alone."""
    n = 0
    while n < len(plan.steps) and plan.steps[n].level == "reg":
        n += 1
    return n


def _grp_reduce(plan, fp, leaf, G):
    """Plain Python (traced): one group's slice of the grouped plan -- its leaves (block by block), the elem fold, the block
    digit's first register factor. The group index is the loader's (a device value); the slice's key carries 0 there."""
    assert (
        plan.steps[0].digit == "elem"
        and plan.steps[1].digit == "block"
        and plan.steps[1].radix == G
    )
    state = {}
    for kk in range(G):
        for e in range(V):
            state[(e, kk, 0)] = leaf((e, kk, 0))
    state = canon.apply_step(plan, plan.steps[0], state, None, fp)
    state = canon.apply_step(plan, plan.steps[1], state, None, fp)
    assert list(state) == [(None, None, 0)]
    return state[(None, None, 0)]


def _grp_combine(plan, fp, parts, n):
    """Plain Python (traced): the block digit's second register factor over the groups' partials -> the thread's partial."""
    assert (
        plan.steps[2].digit == "block"
        and plan.steps[2].level == "reg"
        and plan.steps[2].radix == n
    )
    state = canon.apply_step(
        plan, plan.steps[2], {(None, None, j): parts[j] for j in range(n)}, None, fp
    )
    return state[plan.final_key]


@cute.jit
def _grp_partial(
    k,
    plan,
    which: cutlass.Constexpr,
    fast: cutlass.Constexpr,
    g: Int32,
    t: Int32,
    w: Int32,
    c_rank: Int32,
    rg: Int32,
    M: Int64,
    N: Int32,
    row_ok,
    mX: cute.Tensor,
    idX: cute.Tensor,
    tiler_mn: cute.Shape,
    thr_x,
    atom_x,
    nm: Float32,
    c: Float32,
    mix: cutlass.Constexpr = None,
) -> Float32:
    """One group's partial of one pass (``which`` 0 = max, 1 = sum): ``fast`` = the full group's unpredicated form, ``mix`` =
    the row's alignment class when a narrow-vector member reads the group through aligned pieces."""
    fp = CuteF32
    coords = {"lane": t, "warp": w, "cta": c_rank, "grid": 0}
    loader = _RowLoader(
        k,
        plan,
        coords,
        mX,
        idX,
        tiler_mn,
        rg,
        M,
        N,
        thr_x,
        atom_x,
        cta_base=c_rank * k.cfg.blocks_per_cta(k.N),
        row_ok=row_ok,
    )
    loader.grp, loader.nblk = g, k.grp
    if cutlass.const_expr(fast):
        loader.pieces = mix_pieces(mix) if mix is not None else vec_pieces(k.vec)
    loader.nm, loader.c = nm, c
    return _grp_reduce(
        plan, fp, loader.max_leaf if which == 0 else loader.sum_leaf, k.grp
    )


@cute.jit
def _grp_full(
    k,
    plan,
    which: cutlass.Constexpr,
    cls: Int32,
    g: Int32,
    t: Int32,
    w: Int32,
    c_rank: Int32,
    rg: Int32,
    M: Int64,
    N: Int32,
    row_ok,
    mX: cute.Tensor,
    idX: cute.Tensor,
    tiler_mn: cute.Shape,
    thr_x,
    atom_x,
    nm: Float32,
    c: Float32,
) -> Float32:
    """A full group's partial: the unpredicated vector form, or -- a narrow-vector member -- the mixed-width form of the
    row's alignment class ``cls`` (0..3; warp-uniform)."""
    part = Float32(0.0)
    if cutlass.const_expr(k.mix):
        if cls == 0:
            part = _grp_partial(
                k,
                plan,
                which,
                True,
                g,
                t,
                w,
                c_rank,
                rg,
                M,
                N,
                row_ok,
                mX,
                idX,
                tiler_mn,
                thr_x,
                atom_x,
                nm,
                c,
                0,
            )
        else:
            if cls == 1:
                part = _grp_partial(
                    k,
                    plan,
                    which,
                    True,
                    g,
                    t,
                    w,
                    c_rank,
                    rg,
                    M,
                    N,
                    row_ok,
                    mX,
                    idX,
                    tiler_mn,
                    thr_x,
                    atom_x,
                    nm,
                    c,
                    1,
                )
            else:
                if cls == 2:
                    part = _grp_partial(
                        k,
                        plan,
                        which,
                        True,
                        g,
                        t,
                        w,
                        c_rank,
                        rg,
                        M,
                        N,
                        row_ok,
                        mX,
                        idX,
                        tiler_mn,
                        thr_x,
                        atom_x,
                        nm,
                        c,
                        2,
                    )
                else:
                    part = _grp_partial(
                        k,
                        plan,
                        which,
                        True,
                        g,
                        t,
                        w,
                        c_rank,
                        rg,
                        M,
                        N,
                        row_ok,
                        mX,
                        idX,
                        tiler_mn,
                        thr_x,
                        atom_x,
                        nm,
                        c,
                        3,
                    )
    else:
        part = _grp_partial(
            k,
            plan,
            which,
            True,
            g,
            t,
            w,
            c_rank,
            rg,
            M,
            N,
            row_ok,
            mX,
            idX,
            tiler_mn,
            thr_x,
            atom_x,
            nm,
            c,
        )
    return part


@cute.jit
def _grp_pass(
    k,
    plan,
    which: cutlass.Constexpr,
    g: Int32,
    first_blk: Int32,
    ident: Float32,
    t: Int32,
    w: Int32,
    c_rank: Int32,
    rg: Int32,
    M: Int64,
    N: Int32,
    row_ok,
    mX: cute.Tensor,
    idX: cute.Tensor,
    tiler_mn: cute.Shape,
    thr_x,
    atom_x,
    nm: Float32,
    c: Float32,
    cls: Int32,
) -> Float32:
    """Group ``g`` of the thread's share in one pass: full -> the fast form, boundary -> the predicated form, dead (or the row
    absent) -> the combine's identity. Warp-uniform conditions (no divergence)."""
    b0 = first_blk + g * k.grp
    live = row_ok & ((b0 * BLOCK) < N)
    full = ((b0 + k.grp) * BLOCK) <= N
    part = ident
    if live:
        if full:
            part = _grp_full(
                k,
                plan,
                which,
                cls,
                g,
                t,
                w,
                c_rank,
                rg,
                M,
                N,
                row_ok,
                mX,
                idX,
                tiler_mn,
                thr_x,
                atom_x,
                nm,
                c,
            )
        else:
            part = _grp_partial(
                k,
                plan,
                which,
                False,
                g,
                t,
                w,
                c_rank,
                rg,
                M,
                N,
                row_ok,
                mX,
                idX,
                tiler_mn,
                thr_x,
                atom_x,
                nm,
                c,
            )
    return part


@cute.jit
def _grp_outputs(
    k,
    fast: cutlass.Constexpr,
    g: Int32,
    t: Int32,
    w: Int32,
    c_rank: Int32,
    rg: Int32,
    M: Int64,
    N: Int32,
    row_ok,
    mX: cute.Tensor,
    mY: cute.Tensor,
    idX: cute.Tensor,
    tiler_mn: cute.Shape,
    thr_x,
    atom_x,
    thr_y,
    atom_y,
    nm: Float32,
    c: Float32,
    inv_s: Float32,
    nlg: Float32,
    mix: cutlass.Constexpr = None,
):
    """One group's row outputs (pass 3): the blocks re-read, the outputs formed and stored (unpredicated in a full group;
    through the aligned pieces of the class ``mix`` for a narrow-vector member)."""
    fp = CuteF32
    coords = {"lane": t, "warp": w, "cta": c_rank, "grid": 0}
    loader = _RowLoader(
        k,
        k.plan_sum_g,
        coords,
        mX,
        idX,
        tiler_mn,
        rg,
        M,
        N,
        thr_x,
        atom_x,
        cta_base=c_rank * k.cfg.blocks_per_cta(k.N),
        row_ok=row_ok,
    )
    loader.grp, loader.nblk = g, k.grp
    if cutlass.const_expr(fast):
        loader.pieces = mix_pieces(mix) if mix is not None else vec_pieces(k.vec)
    loader.nm, loader.c = nm, c
    for kk in cutlass.range_constexpr(k.grp):
        kg = loader.k_global(kk)
        gY = thr_y.partition_S(cute.local_tile(mY, tiler_mn, (rg, kg)))
        if cutlass.const_expr(fast):
            ys = [None] * V
            _row_outputs(
                k,
                loader,
                kk,
                ys,
                nm,
                c,
                inv_s if k.mode.probs else None,
                nlg if k.mode.logprobs else None,
                mY.element_type,
                fp,
            )
            _piece_store(
                gY,
                mY.element_type,
                mix_pieces(mix) if mix is not None else vec_pieces(k.vec_out),
                ys,
            )
        else:
            fy = cute.make_fragment_like(gY)
            _row_outputs(
                k,
                loader,
                kk,
                fy,
                nm,
                c,
                inv_s if k.mode.probs else None,
                nlg if k.mode.logprobs else None,
                mY.element_type,
                fp,
            )
            pred_y = loader.predicate(
                kk,
                thr_y.partition_S(cute.local_tile(idX, tiler_mn, (rg, kg))),
                k.vec_out,
            )
            cute.copy(atom_y, fy, gY, pred=pred_y)


@cute.jit
def _grp_out_full(
    k,
    cls: Int32,
    g: Int32,
    t: Int32,
    w: Int32,
    c_rank: Int32,
    rg: Int32,
    M: Int64,
    N: Int32,
    row_ok,
    mX: cute.Tensor,
    mY: cute.Tensor,
    idX: cute.Tensor,
    tiler_mn: cute.Shape,
    thr_x,
    atom_x,
    thr_y,
    atom_y,
    nm: Float32,
    c: Float32,
    inv_s: Float32,
    nlg: Float32,
):
    """A full group's row outputs: the unpredicated form, or -- a narrow-vector member -- the mixed-width form of the class
    ``cls`` both rows share (0..3), the one-element unpredicated form when the input and output rows differ in class (4)."""
    if cutlass.const_expr(k.mix):
        if cls == 0:
            _grp_outputs(
                k,
                True,
                g,
                t,
                w,
                c_rank,
                rg,
                M,
                N,
                row_ok,
                mX,
                mY,
                idX,
                tiler_mn,
                thr_x,
                atom_x,
                thr_y,
                atom_y,
                nm,
                c,
                inv_s,
                nlg,
                0,
            )
        else:
            if cls == 1:
                _grp_outputs(
                    k,
                    True,
                    g,
                    t,
                    w,
                    c_rank,
                    rg,
                    M,
                    N,
                    row_ok,
                    mX,
                    mY,
                    idX,
                    tiler_mn,
                    thr_x,
                    atom_x,
                    thr_y,
                    atom_y,
                    nm,
                    c,
                    inv_s,
                    nlg,
                    1,
                )
            else:
                if cls == 2:
                    _grp_outputs(
                        k,
                        True,
                        g,
                        t,
                        w,
                        c_rank,
                        rg,
                        M,
                        N,
                        row_ok,
                        mX,
                        mY,
                        idX,
                        tiler_mn,
                        thr_x,
                        atom_x,
                        thr_y,
                        atom_y,
                        nm,
                        c,
                        inv_s,
                        nlg,
                        2,
                    )
                else:
                    if cls == 3:
                        _grp_outputs(
                            k,
                            True,
                            g,
                            t,
                            w,
                            c_rank,
                            rg,
                            M,
                            N,
                            row_ok,
                            mX,
                            mY,
                            idX,
                            tiler_mn,
                            thr_x,
                            atom_x,
                            thr_y,
                            atom_y,
                            nm,
                            c,
                            inv_s,
                            nlg,
                            3,
                        )
                    else:
                        _grp_outputs(
                            k,
                            True,
                            g,
                            t,
                            w,
                            c_rank,
                            rg,
                            M,
                            N,
                            row_ok,
                            mX,
                            mY,
                            idX,
                            tiler_mn,
                            thr_x,
                            atom_x,
                            thr_y,
                            atom_y,
                            nm,
                            c,
                            inv_s,
                            nlg,
                        )
    else:
        _grp_outputs(
            k,
            True,
            g,
            t,
            w,
            c_rank,
            rg,
            M,
            N,
            row_ok,
            mX,
            mY,
            idX,
            tiler_mn,
            thr_x,
            atom_x,
            thr_y,
            atom_y,
            nm,
            c,
            inv_s,
            nlg,
        )


@cute.jit
def _grp_out(
    k,
    g: Int32,
    first_blk: Int32,
    t: Int32,
    w: Int32,
    c_rank: Int32,
    rg: Int32,
    M: Int64,
    N: Int32,
    row_ok,
    mX: cute.Tensor,
    mY: cute.Tensor,
    idX: cute.Tensor,
    tiler_mn: cute.Shape,
    thr_x,
    atom_x,
    thr_y,
    atom_y,
    nm: Float32,
    c: Float32,
    inv_s: Float32,
    nlg: Float32,
    cls: Int32,
):
    """Group ``g``'s row outputs: the fast form, the predicated form, or nothing (dead group / absent row)."""
    b0 = first_blk + g * k.grp
    live = row_ok & ((b0 * BLOCK) < N)
    full = ((b0 + k.grp) * BLOCK) <= N
    if live:
        if full:
            _grp_out_full(
                k,
                cls,
                g,
                t,
                w,
                c_rank,
                rg,
                M,
                N,
                row_ok,
                mX,
                mY,
                idX,
                tiler_mn,
                thr_x,
                atom_x,
                thr_y,
                atom_y,
                nm,
                c,
                inv_s,
                nlg,
            )
        else:
            _grp_outputs(
                k,
                False,
                g,
                t,
                w,
                c_rank,
                rg,
                M,
                N,
                row_ok,
                mX,
                mY,
                idX,
                tiler_mn,
                thr_x,
                atom_x,
                thr_y,
                atom_y,
                nm,
                c,
                inv_s,
                nlg,
            )


class LSERowKernel:
    """``lse.row`` for one ``Kp`` bucket (``N`` is a runtime argument), one :class:`Mode` and one temperature form."""

    def __init__(
        self,
        dtype: cutlass.Numeric,
        Kp: int,
        cfg: LSEConfig,
        mode: Mode,
        temp_rows: bool,
        k_slots: int = 1,
    ):
        N = (
            Kp * BLOCK
        )  # a representative N of this bucket: everything below depends on N only via Kp
        cfg.validate(N)
        self.dtype, self.N, self.Kp, self.cfg, self.mode = dtype, N, Kp, cfg, mode
        self.temp_rows = temp_rows
        # token ids per row the log-probability output is specialised for: 1 (one id, every thread forms it) or a
        # multiple of 32 (the lanes of warp 0 take the ids in turn; `K` at run time predicates the tail)
        assert k_slots == 1 or (k_slots > 0 and k_slots % LANES == 0), k_slots
        self.k_slots = k_slots
        # the converted row outputs: the softmax in the input dtype, the 16-bit log-softmax member
        self.out_dtype = (
            dtype
            if ((mode.probs and not mode.probs_f32) or mode.logprobs_cvt)
            else Float32
        )
        pl = cfg.placement(N)
        self.plan_max = canon.plan(max_reduction(N, None), pl)
        self.plan_sum = canon.plan(sum_reduction(N, None), pl)
        assert self.plan_max.units["grid"] == 1
        self.W = self.plan_max.units["warp"]
        self.C = self.plan_max.units["cta"]
        assert cfg.cluster == self.C and self.plan_max.units["lane"] == LANES
        self.rows = cfg.rows_per_cta
        self.kpw = cfg.blocks_per_warp(N)
        self.vec = cfg.vec_elems
        self.num_threads = cfg.num_threads
        # the group form of the re-reading members: the same placement with the thread's block factor split (G, kpw / G)
        self.grp = group_blocks(cfg, N, dtype.width // 8, mode.row_output)
        if self.grp:
            plg = grouped_placement(cfg, N, self.grp)
            self.plan_max_g = canon.plan(max_reduction(N, None), plg)
            self.plan_sum_g = canon.plan(sum_reduction(N, None), plg)
            self.ngrp = self.kpw // self.grp
        # a narrow-vector member (an odd vocabulary) runs its full groups through aligned pieces chosen by the row's class
        self.mix = bool(self.grp) and cfg.vec_elems < MIX_MAX
        # the live-CTA launch: the re-reading clusters only (the register-kept and staged clusters launch the whole cluster, as
        # they always did: their kernels are untouched)
        self.live = cfg.cluster > 1 and cfg.stage == "reread"
        warp_steps = [i for i, s in enumerate(self.plan_max.steps) if s.level == "warp"]
        self.n_entries = max(
            (len(self.plan_max.keys_at(i)) for i in warp_steps), default=0
        )
        cta_steps = [i for i, s in enumerate(self.plan_max.steps) if s.level == "cta"]
        self.n_entries_cta = max(
            (len(self.plan_max.keys_at(i)) for i in cta_steps), default=0
        )
        self.elem_bytes = dtype.width // 8
        if cfg.stage == "smem":
            assert cfg.smem_stage_ok(N, self.elem_bytes), (
                "smem staging needs 16-byte vectors, aligned rows and a tile under budget"
            )
        # the output's vector: the same element ownership, at most 16 bytes per copy
        self.vec_out = min(self.vec, max(1, 128 // self.out_dtype.width))

    def _tv_layout(self, vec: int):
        rows = self.rows
        shape = ((LANES, rows), (vec, V // vec, 1))
        stride = ((V * rows, 1), (rows, vec * rows, V * rows))
        return cute.make_layout(shape, stride=stride)

    def _smem_bytes(self) -> int:
        b = self.rows * self.n_entries * self.W * LANES * 4 if self.W > 1 else 0
        if self.C > 1:
            b += self.rows * self.n_entries_cta * LANES * 4
        if self.cfg.stage == "smem":
            b += self.cfg.smem_tile_bytes(self.N, self.elem_bytes) + 128
        return b

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,
        mY: cute.Tensor,
        mLse: cute.Tensor,
        mTok: cute.Tensor,
        mLogp: cute.Tensor,
        mTemp: cute.Tensor,
        c_const: Float32,
        M: Int64,
        N: Int32,
        K: Int32,
        enable_pdl: Int32,
        stream,
    ):
        # A re-reading cluster member launches only the CTAs that own blocks inside N: CTA c owns blocks
        # [c Kp / C, (c + 1) Kp / C), so with N in the upper half of its bucket the last CTAs would own padding only (3 of 8 at
        # 151936) and hold their SMs at the cluster's barriers. The live count is a function of N alone (more than C / 2: N
        # fills over half its bucket).
        c_live = Int32(self.C)
        if cutlass.const_expr(self.live):
            c_live = cute.ceil_div(cute.ceil_div(N, BLOCK), self.Kp // self.C)
        k = self.kernel(
            mX,
            mY,
            mLse,
            mTok,
            mLogp,
            mTemp,
            c_const,
            M,
            N,
            K,
            c_live,
            self._tv_layout(self.vec),
            self._tv_layout(self.vec_out),
            (self.rows, BLOCK),
        )
        if cutlass.const_expr(self.live):
            k.launch(
                grid=[cute.ceil_div(M, self.rows) * c_live, 1, 1],
                block=[self.num_threads, 1, 1],
                cluster=[c_live, 1, 1],
                smem=self._smem_bytes(),
                stream=stream,
                use_pdl=enable_pdl,
            )
        elif cutlass.const_expr(self.C > 1):
            k.launch(
                grid=[cute.ceil_div(M, self.rows) * self.C, 1, 1],
                block=[self.num_threads, 1, 1],
                cluster=[self.C, 1, 1],
                smem=self._smem_bytes(),
                stream=stream,
                use_pdl=enable_pdl,
            )
        else:
            k.launch(
                grid=[cute.ceil_div(M, self.rows), 1, 1],
                block=[self.num_threads, 1, 1],
                smem=self._smem_bytes(),
                stream=stream,
                use_pdl=enable_pdl,
            )

    @cute.kernel
    def kernel(
        self,
        mX: cute.Tensor,
        mY: cute.Tensor,
        mLse: cute.Tensor,
        mTok: cute.Tensor,
        mLogp: cute.Tensor,
        mTemp: cute.Tensor,
        c_const: Float32,
        M: Int64,
        N: Int32,
        K: Int32,
        c_live: Int32,
        tv_layout: cute.Layout,
        tv_layout_out: cute.Layout,
        tiler_mn: cute.Shape,
    ):
        fp = CuteF32
        bidx, _, _ = cute.arch.block_idx()
        cute.arch.griddepcontrol_wait()  # no effect unless the launch carried the PDL attribute (a runtime launch argument)
        W, rows = self.W, self.rows
        warp_idx = cute.arch.warp_idx()
        lane_idx = cute.arch.lane_idx()

        # ---- unit coordinates: (row group = cluster, CTA in cluster, row in CTA, warp in row, lane) -----------------
        if cutlass.const_expr(self.C > 1):
            c_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
            if cutlass.const_expr(self.live):
                rg = bidx // c_live  # the launched cluster: the live CTAs only
            else:
                rg = bidx // self.C
        else:
            c_rank = Int32(0)
            rg = bidx
        row_in_cta = warp_idx // W
        w = warp_idx % W
        t = lane_idx
        vtid = t + LANES * row_in_cta
        coords = {"lane": t, "warp": w, "cta": c_rank, "grid": 0}
        row = rg.to(Int64) * rows + row_in_cta
        row_ok = row < M
        row_c = _select(
            row_ok, row, M - 1
        )  # an in-bounds row index for the per-row scalar loads of tail rows

        # ---- smem: the staged tile, the cross-warp exchange, the cross-CTA exchange ----------------------------------
        smem = cutlass.utils.SmemAllocator()
        xbuf = cbuf = smem_x = None
        if cutlass.const_expr(self.cfg.stage == "smem"):
            smem_x = smem.allocate_tensor(
                mX.element_type,
                cute.make_ordered_layout(
                    (rows, self.cfg.blocks_per_cta(self.N) * BLOCK), order=(1, 0)
                ),
                byte_alignment=16,
            )
        if cutlass.const_expr(W > 1):
            xbuf = smem.allocate_tensor(
                Float32,
                cute.make_layout((rows, self.n_entries, W, LANES)),
                byte_alignment=16,
            )
        if cutlass.const_expr(self.C > 1):
            cbuf = smem.allocate_tensor(
                Float32,
                cute.make_layout((rows, self.n_entries_cta, LANES)),
                byte_alignment=16,
            )

        # ---- tiled copies ----------------------------------------------------------------------------------------
        in_bits = self.vec * mX.element_type.width
        thr_x, atom_x = _tiled_copy(mX, in_bits, tv_layout, tiler_mn, vtid)
        thr_async = atom_async = None
        if cutlass.const_expr(self.cfg.stage == "smem"):
            atom_async = cute.make_copy_atom(
                cute.nvgpu.cpasync.CopyG2SOp(),
                mX.element_type,
                num_bits_per_copy=in_bits,
            )
            thr_async = cute.make_tiled_copy(atom_async, tv_layout, tiler_mn).get_slice(
                vtid
            )
        idX = cute.make_identity_tensor(mX.shape)

        # ---- the scale ---------------------------------------------------------------------------------------------
        if cutlass.const_expr(self.temp_rows):
            c = scale(fp, mTemp[row_c])
        else:
            c = c_const

        # ===== pass 1: the row maximum (driven by the plan) =============================================================
        loader = _RowLoader(
            self,
            self.plan_max,
            coords,
            mX,
            idX,
            tiler_mn,
            rg,
            M,
            N,
            thr_x,
            atom_x,
            smem_x,
            thr_async,
            atom_async,
            c_rank * self.cfg.blocks_per_cta(self.N),
        )
        peers = _CutePeers(
            xbuf,
            row_in_cta,
            w,
            lane_idx,
            cbuf,
            c_rank,
            c_live if self.live else None,
            self.C // 2 + 1,
        )
        peers.ident = (
            NEG_INF  # the max pass's identity (a sibling CTA that was not launched)
        )
        if cutlass.const_expr(self.grp):
            # The re-reading members run the GROUP FORM: the thread's share of `kpw` blocks as `ngrp` groups of `grp` blocks
            # in a runtime loop, each group -- warp-uniformly, so without divergence --
            #   full     (its last column inside N, the row present): unpredicated loads and stores, no -inf fill;
            #   boundary (some column inside N): the predicated form;
            #   dead     (beyond N, or the row absent): the combine's identity, no work (the padded tail of the Kp bucket:
            #            42 % of the tree at 151936).
            # The groups' partials meet in the block digit's second register factor (`plan_*_g`: the member's placement with
            # the thread's block factor split (grp, ngrp) -- the same tree), then the member's own plan runs its lane / warp /
            # cluster steps from the thread's partial. One fast and one boundary body of `grp` blocks per pass instead of `kpw`
            # unrolled predicated blocks: 3-9x less code, and every load of a full group is free to issue ahead.
            first_blk = c_rank * self.cfg.blocks_per_cta(self.N) + w * self.kpw
            cls_x = Int32(0)
            if cutlass.const_expr(self.mix):
                # the row's alignment class: the thread's run starts a multiple of 8 elements into the row, so every lane agrees
                ax = thr_x.partition_S(
                    cute.local_tile(mX, tiler_mn, (rg, first_blk))
                ).iterator.toint()
                cls_x = ((ax // self.elem_bytes) & 3).to(Int32)
            parts_m = cute.make_rmem_tensor(cute.make_layout(self.ngrp), Float32)
            for g in cutlass.range(self.ngrp, unroll=1):
                parts_m[g] = _grp_pass(
                    self,
                    self.plan_max_g,
                    0,
                    g,
                    first_blk,
                    Float32(NEG_INF),
                    t,
                    w,
                    c_rank,
                    rg,
                    M,
                    N,
                    row_ok,
                    mX,
                    idX,
                    tiler_mn,
                    thr_x,
                    atom_x,
                    Float32(0.0),
                    Float32(0.0),
                    cls_x,
                )
            m = canon.run(
                self.plan_max,
                {
                    self.plan_max.final_key: _grp_combine(
                        self.plan_max_g, fp, parts_m, self.ngrp
                    )
                },
                _n_reg_steps(self.plan_max),
                peers,
                fp,
            )
        else:
            state, start = canon.init_state(self.plan_max, fp, loader.max_leaf)
            m = canon.run(self.plan_max, state, start, peers, fp)
        nm = fp.neg(m)

        # ===== pass 2: the sum of exponentials (the same plan shape) ======================================================
        loader.nm, loader.c = nm, c
        peers.ident = 0.0  # the sum pass's identity
        if cutlass.const_expr(self.grp):
            parts_s = cute.make_rmem_tensor(cute.make_layout(self.ngrp), Float32)
            for g in cutlass.range(self.ngrp, unroll=1):
                parts_s[g] = _grp_pass(
                    self,
                    self.plan_sum_g,
                    1,
                    g,
                    first_blk,
                    Float32(0.0),
                    t,
                    w,
                    c_rank,
                    rg,
                    M,
                    N,
                    row_ok,
                    mX,
                    idX,
                    tiler_mn,
                    thr_x,
                    atom_x,
                    nm,
                    c,
                    cls_x,
                )
            s = canon.run(
                self.plan_sum,
                {
                    self.plan_sum.final_key: _grp_combine(
                        self.plan_sum_g, fp, parts_s, self.ngrp
                    )
                },
                _n_reg_steps(self.plan_sum),
                peers,
                fp,
            )
        else:
            state, start = canon.init_state(self.plan_sum, fp, loader.sum_leaf)
            s = canon.run(self.plan_sum, state, start, peers, fp)

        # ===== the per-row scalars ===========================================================================================
        lg2s = None
        if cutlass.const_expr(self.mode.lse or self.mode.logp or self.mode.logprobs):
            lg2s = lg2(fp, s)
        if cutlass.const_expr(self.mode.lse):
            lse_v = lse_nat(fp, m, c, lg2s)
            if t == 0:
                if w == 0:
                    if c_rank == 0:
                        if row_ok:
                            mLse[row] = lse_v
        if cutlass.const_expr(self.mode.logp):
            nlg2s = fp.neg(lg2s)
            if cutlass.const_expr(self.k_slots == 1):
                # one id per row: every thread forms it, thread 0 of the row's first CTA stores it
                tok = mTok[row_c, 0]
                tok_ok = (tok >= 0) & (tok < N.to(Int64))
                tok_c = _select(tok_ok, tok, Int64(0))
                xt = mX[row_c, tok_c].to(Float32)
                lp = logp(fp, shifted(fp, xt, nm, c), nlg2s)
                lp = _select(tok_ok, lp, Float32(NAN))
                if t == 0:
                    if w == 0:
                        if c_rank == 0:
                            if row_ok:
                                mLogp[row, 0] = lp
            else:
                # K ids per row: lane `t` of every warp forms ids t, t + 32, ... (the same chain per id; the gathers of
                # a warp's lanes are independent loads), warp 0 of the row's first CTA stores the ids below `K`
                for it in cutlass.range_constexpr(self.k_slots // LANES):
                    kk = Int32(it * LANES) + t
                    k_ok = kk < K
                    kc = _select(k_ok, kk, Int32(0))
                    tok = mTok[row_c, kc]
                    tok_ok = (tok >= 0) & (tok < N.to(Int64))
                    tok_c = _select(tok_ok, tok, Int64(0))
                    xt = mX[row_c, tok_c].to(Float32)
                    lp = logp(fp, shifted(fp, xt, nm, c), nlg2s)
                    lp = _select(tok_ok, lp, Float32(NAN))
                    if w == 0:
                        if c_rank == 0:
                            if row_ok:
                                if k_ok:
                                    mLogp[row, kc] = lp

        # ===== pass 3: the row outputs ======================================================================================
        if cutlass.const_expr(self.mode.row_output):
            thr_y, atom_y = _tiled_copy(
                mY, self.vec_out * mY.element_type.width, tv_layout_out, tiler_mn, vtid
            )
            inv_s = inv_sum(fp, s) if cutlass.const_expr(self.mode.probs) else None
            nlg = fp.neg(lg2s) if cutlass.const_expr(self.mode.logprobs) else None
            if cutlass.const_expr(self.grp):
                cls_y = Int32(0)
                if cutlass.const_expr(self.mix):
                    # the mixed-width pieces serve the loads and the stores of a block: both rows must share the class
                    ay = thr_y.partition_S(
                        cute.local_tile(mY, tiler_mn, (rg, first_blk))
                    ).iterator.toint()
                    ay_cls = ((ay // (mY.element_type.width // 8)) & 3).to(Int32)
                    cls_y = _select(ay_cls == cls_x, cls_x, Int32(4))
                for g in cutlass.range(self.ngrp, unroll=1):
                    _grp_out(
                        self,
                        g,
                        first_blk,
                        t,
                        w,
                        c_rank,
                        rg,
                        M,
                        N,
                        row_ok,
                        mX,
                        mY,
                        idX,
                        tiler_mn,
                        thr_x,
                        atom_x,
                        thr_y,
                        atom_y,
                        nm,
                        c,
                        inv_s if inv_s is not None else Float32(0.0),
                        nlg if nlg is not None else Float32(0.0),
                        cls_y,
                    )
            else:
                for kk in cutlass.range_constexpr(self.kpw):
                    kg = loader.k_global(kk)
                    cY = cute.local_tile(idX, tiler_mn, (rg, kg))
                    pred_y = loader.predicate(kk, thr_y.partition_S(cY), self.vec_out)
                    gY = thr_y.partition_S(cute.local_tile(mY, tiler_mn, (rg, kg)))
                    fy = cute.make_fragment_like(gY)
                    _row_outputs(
                        self, loader, kk, fy, nm, c, inv_s, nlg, mY.element_type, fp
                    )
                    cute.copy(atom_y, fy, gY, pred=pred_y)

        peers.finish()
        cute.arch.griddepcontrol_launch_dependents()


def _row_outputs(k, loader, kk, fy, nm, c, inv_s, nlg, out_dtype, fp):
    """The output elements of block ``kk`` (plain Python at trace time): ``z`` recomputed identically from the kept /
    re-read fragment, then the probability (converted to the output dtype) or the log-probability (fp32, or converted
    once to the input dtype for the 16-bit output member)."""
    for e in range(V):
        z = shifted(fp, loader.x(kk, e), nm, c)
        if k.mode.probs:
            fy[e] = prob(fp, fp.ex2(z), inv_s).to(out_dtype)
        elif k.mode.logprobs_cvt:
            fy[e] = logp(fp, z, nlg).to(out_dtype)
        else:
            fy[e] = logp(fp, z, nlg)


def kernel_name(
    mode: Mode,
    dtype_str: str,
    Kp: int,
    cfg: LSEConfig,
    temp_rows: bool,
    enable_pdl: bool,
    k_slots: int = 1,
) -> str:
    # PDL is a runtime launch argument (enable_pdl is accepted and ignored): not in the name
    return jit.sanitize_symbol_name(
        f"lse_{mode.name}_{dtype_str}_Kp{Kp}_{cfg.describe()}_{'trow' if temp_rows else 'tconst'}"
        + (f"_k{k_slots}" if k_slots != 1 else "")
    )


def k_slots_for(K: int) -> int:
    """The compile-time id slots per row serving ``K`` ids: 1, else the multiple of 32 at or above ``K``."""
    return 1 if K <= 1 else LANES * (-(-int(K) // LANES))


def _key(dtype_str, N, cfg, mode, temp_rows, enable_pdl, k_slots=1):
    """The compile key of the kernel serving ``N``: the Kp bucket, the config, the mode, the temperature form, the id slots
    (PDL is a runtime launch argument: ``enable_pdl`` is accepted and ignored)."""
    from .schedule import padded_blocks

    return (dtype_str, padded_blocks(N), cfg, mode, bool(temp_rows), False, k_slots)


def get_compiled_kernel(
    dtype_str: str,
    N: int,
    cfg: LSEConfig,
    mode: Mode,
    temp_rows: bool,
    enable_pdl: bool,
    k_slots: int = 1,
):
    """The compiled kernel serving vocabulary ``N``: one per (dtype, Kp bucket, config, mode, temperature form, id slots);
    ``N``, ``M``, ``K``, the row stride and PDL are runtime arguments (``enable_pdl`` is accepted and ignored)."""
    return _compile_bucket(
        *_key(dtype_str, N, cfg, mode, temp_rows, enable_pdl, k_slots)
    )


def precompile(
    dtype_str: str,
    N: int,
    cfg: LSEConfig,
    mode: Mode,
    temp_rows: bool,
    enable_pdl: bool,
    k_slots: int = 1,
) -> None:
    """Compile the kernel serving ``N`` into the on-disk cache without loading it, outside the op family's module lock
    (:func:`jit.precompile`): what a precompile pool's worker calls. ``get_compiled_kernel`` holds the lock for the whole build
    (concurrent processes missing the same kernel compile it once), so workers compiling different kernels of one family
    through it would run serially."""
    jit.precompile(
        LSE_MODULE,
        *_spec(*_key(dtype_str, N, cfg, mode, temp_rows, enable_pdl, k_slots)),
    )


def _spec(
    dtype_str: str,
    Kp: int,
    cfg: LSEConfig,
    mode: Mode,
    temp_rows: bool,
    enable_pdl: bool,
    k_slots: int = 1,
):
    """The cache object's name and the compile function of one Kp bucket and specialisation."""
    from ..fp_interface.cute import get_cutlass_dtype

    dtype = get_cutlass_dtype(dtype_str)
    name = kernel_name(mode, dtype_str, Kp, cfg, temp_rows, enable_pdl, k_slots)

    def compile_fn():
        obj = LSERowKernel(dtype, Kp, cfg, mode, temp_rows, k_slots)
        sym_m, sym_n = cute.sym_int(64), cute.sym_int(32)

        def rows(dt, vec, shape):
            return cute.runtime.make_fake_tensor(
                dt,
                shape,
                (cute.sym_int64(divisibility=vec), 1),
                assumed_align=max(vec * (dt.width // 8), 1),
            )

        def vector(dt, align):
            # every per-row vector has its own size symbol: the FFI entry then checks ndim / dtype only, so the
            # unused ones may be small dummies
            return cute.runtime.make_fake_tensor(
                dt, (cute.sym_int(32),), (1,), assumed_align=align
            )

        # the row output shares the input's shape symbols when it is written; otherwise it is a dummy of any shape
        y_shape = (
            (sym_m, sym_n) if mode.row_output else (cute.sym_int(64), cute.sym_int(32))
        )

        def ids(dt, align):
            # the token ids and their log-probabilities: (rows, K) with their own size symbols (dummies when unused)
            return cute.runtime.make_fake_tensor(
                dt,
                (cute.sym_int(64), cute.sym_int(32)),
                (cute.sym_int64(divisibility=1), 1),
                assumed_align=align,
            )

        args = (
            rows(dtype, cfg.vec_elems, (sym_m, sym_n)),
            rows(obj.out_dtype, obj.vec_out, y_shape),
            vector(Float32, 4),
            ids(Int64, 8),
            ids(Float32, 4),
            vector(Float32, 4),
        )
        stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        return cute.compile(
            obj,
            *args,
            Float32(1.0),
            Int64(1),
            Int32(1),
            Int32(1),
            Int32(0),
            stream_fake,
            options="--enable-tvm-ffi",
        )

    return name, compile_fn


@functools.cache
def _compile_bucket(*key):
    """Compile, or load from the cache, the kernel of one compile key (the serving path: the module lock is held for the
    whole build)."""
    return jit.build_and_load(LSE_MODULE, *_spec(*key))
