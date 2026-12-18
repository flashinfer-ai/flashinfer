# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Canonical dataflow of the W4A16 MoE classes ``moe.w4a16.<act>``: MXFP4 expert weights x bf16 activations.

The class decodes every expert weight element with the ``mxfp4`` decode, ``deq(c, s) = bf16(e2m1(c)) * 2^(s - 127)`` for
the e2m1 code ``c`` and the UE8M0 byte ``s`` of its 32-element block, and is the bf16 class (:mod:`.spec`) on the decoded
weights. The decode is one ``mul.rn.bf16`` of two exact values and is exact for every scale byte up to 252: bf16 has the
UE8M0 exponent's 8 bits and its bias 127 and e2m1 has one mantissa bit (``s = 0`` gives the bf16 subnormal ``2^-127``
times the code; at ``s`` 253 / 254 the codes whose product reaches ``2^128`` round to +-inf, as the one ``mul.rn`` does).
``s = 255`` is the MX encoding's NaN scale (``mxfp4.quant`` writes it only for an all-NaN block): outside the class's
domain (a NaN payload is not specified).
Hence no new term: the GEMM folds are the dense bf16 class's (``gemm.bf16.kfold``, the opaque ``mma16`` K-step from +0),
the GEMM1 chain (every typed activation of the bf16 classes, the declared sequences: no SFU step), the routing, the
deterministic permutation and the slot-order combine are the bf16 class's, and the output bits are
:class:`flashinfer.fused_moe.BatchInvariantBf16Config`'s on the decoded weights. Where the kernel decodes (the swapped
body's transform warpgroups, into the tensor memory the MMA reads its A operand from) and the k-step it stages
(128 or 256 elements: 8 or 16 ``mma16`` steps per stage, folded in the same order) are placements.
``lean/BIKernels/MoEW4a16.lean`` states the class as the bf16 class's grouped row on the decoded weight column; the generated
``MoEW4a16Cases.lean`` couples its chains and its record space to this module.

The fingerprint is the bf16 class's with the decode named: a run of this class and a run of the bf16 class on the decoded
weights carry different identifiers (different inputs), and their outputs are equal bit for bit.
"""

from __future__ import annotations

import hashlib
from typing import Optional, Sequence

from .mterm import Term, TermAlgebra
from .spec import SOFTMAX_RENORM, MoESpec, RoutingMethod, spec_fingerprint

CLASS = "moe.w4a16"
#: Elements per UE8M0 scale of the weights (the OCP MX block).
MX_BLOCK = 32
#: H and I (the K of the two GEMMs) in whole 128-element decode stages: one 32-bit word of a row's scale bytes per stage.
K_ALIGN = 128
#: The weight decode, as a term name: the e2m1 code widened to bf16 exactly, one ``mul.rn`` by the block's power of two.
DECODE = "mxfp4.decode.bf16[e2m1 * 2^(ue8m0 - 127)]"


class MoEW4a16Spec(MoESpec):
    """Symbolic view of ``moe.w4a16.<act>[H, I, k, E, method]`` for one token: the bf16 class's routing, GEMM1 chain and
    combine (inherited, exact: no SFU step), GEMM2 as the plain conversion of the accumulator leaf. The decode does not
    appear in the chain terms: it maps the stored weight to the bf16 operand of the dense fold (the accumulator leaves are
    that fold's results), which is what makes the class the bf16 class on the decoded weights."""

    def __init__(
        self,
        H: int,
        I: int,
        k: int,
        E: int,
        method: RoutingMethod = SOFTMAX_RENORM,
        alg: Optional[TermAlgebra] = None,
        act: str = "silu",
        params: Sequence[Optional[float]] = (),
        gated: Optional[bool] = None,
    ):
        super().__init__(H, I, k, E, method, "bf16", alg, act, params, gated)

    def gemm2(self, r: int = 0, h: int = 0) -> Term:
        """The GEMM2 epilogue term: ``cvt_bf16(acc2)`` (the dense bf16 class's output conversion)."""
        return self.alg.cvt_out(self.alg.leaf("acc2", r, h), "bf16")

    @property
    def name(self) -> str:
        return f"{CLASS}.{self.act}"


def spec_fingerprint_w4a16(
    H: int,
    I: int,
    k: int,
    E: int,
    method: RoutingMethod = SOFTMAX_RENORM,
    act: str = "silu",
    params: Sequence[Optional[float]] = (),
    gated: Optional[bool] = None,
) -> str:
    """Identifier of the class: the bf16 class's identifier (:func:`.spec.spec_fingerprint` at the same dimensions, chain
    and parameters) and the weight decode."""
    parts = [
        CLASS,
        spec_fingerprint(
            H, I, k, E, method, "bf16", act=act, params=params, gated=gated
        ),
        DECODE,
        f"block={MX_BLOCK}",
    ]
    return "moe-" + hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]
