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

Device-side locality-domain reads for CuTe DSL kernels. They live apart from
:mod:`flashinfer.locality_domain`, which imports without the CuTe DSL; its
:func:`~flashinfer.locality_domain.locality_domain_id_unsupported_reason` tells
on the host whether a kernel using them can run on a device.
"""

from __future__ import annotations

from typing import Optional

from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Int32, dsl_user_op

from .locality_domain import _locality_domain_id_toolkit_reason


@dsl_user_op
def locality_domain_id(
    *, loc: Optional[ir.Location] = None, ip: Optional[ir.InsertionPoint] = None
) -> Int32:
    """PTX ``%locality_domain_id``: the locality domain (die) of the SM this
    thread runs on. Raises while tracing where the CuTe DSL was built with a
    CUDA older than 13.5, whose ptxas does not know the register."""
    reason = _locality_domain_id_toolkit_reason()
    if reason is not None:
        raise RuntimeError(reason)
    return Int32(
        llvm.inline_asm(
            Int32.mlir_type,
            [],
            "mov.u32 $0, %locality_domain_id;",
            "=r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


__all__ = ["locality_domain_id"]
