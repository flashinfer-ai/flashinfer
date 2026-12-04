# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The MXFP4 block scale every pipeline uses: the ``mxfp4_quantize`` rule.

Every pipeline quantizes its BF16 activations and its FP32 GEMM1 -> GEMM2
intermediate in blocks of 32 values with :func:`mx_scale`, so a block gets the
same UE8M0 scale byte and E2M1 codes whichever pipeline runs it, and the ones
``mxfp4_quantize`` gives. The scale byte is ``amax * f32(1/6)`` rounded up to a
power of two, saturating (``cvt.rp.satfinite.ue8m0``: byte 0 is 2^-127, so a
block with ``amax <= 6 * 2^-127`` gets byte 0 and one above it byte 1, also
where ``amax / 6`` is an FP32 subnormal); the codes are the values times
``2^(127 - byte)`` rounded to nearest even (``cvt.rn.satfinite.e2m1``), except
that a block of scale byte 0 is stored as zeros. ``f32(1/6)`` is the value of
``rcp.approx.ftz.f32(6)`` that ``mxfp4_quantize`` multiplies by.
"""

import struct

import cutlass.cute as cute
from cutlass import Float32, Int32

from flashinfer.quantization.quantization_cute_dsl_utils import (
    float_to_ue8m0_fast,
    ue8m0_to_inv_scale_fast,
)

INV6 = struct.unpack("f", struct.pack("f", 1.0 / 6.0))[0]  # float32(1/6)


@cute.jit
def mx_scale(amax: Float32):
    """``(scale byte, multiplier)`` of a block whose largest magnitude is
    ``amax``: the UE8M0 byte as ``Int32`` and the factor its values are
    multiplied by before the E2M1 conversion (0 for byte 0)."""
    byte = float_to_ue8m0_fast(amax * Float32(INV6))
    return Int32(byte), ue8m0_to_inv_scale_fast(byte)
