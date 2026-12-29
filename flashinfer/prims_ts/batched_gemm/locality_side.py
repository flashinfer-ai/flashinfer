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

"""Per-tile choice between the two operand/output sets of a locality split."""

from cutlass import Int32
from cutlass._mlir.dialects import arith
from cutlass.cutlass_dsl import dsl_user_op, extract_mlir_values, new_from_mlir_values

from .config_types import LOCALITY_TILE_SIDE_MASK


@dsl_user_op
def select_locality_side(tile_side, side0, side1, *, loc=None, ip=None):
    """``side1`` for a tile of locality side 1, else ``side0``.

    ``side0`` and ``side1`` are DSL values of one type: TMA descriptors, array
    views or offsets. Do not choose them in a runtime branch. A branch that
    rebinds a value initialized from a resource attribute leaks its result
    into later tiles, so a side-0 tile after a side-1 tile keeps side 1. CUTLASS
    DSL 4.8 and 4.9 also drop a branch-chosen value stored on the resource
    once the work returns.
    """
    if side0 is None:
        return None
    values0 = extract_mlir_values(side0)
    values1 = extract_mlir_values(side1)
    assert len(values0) == len(values1) > 0
    use_side1 = (Int32(tile_side) & Int32(LOCALITY_TILE_SIDE_MASK)) != Int32(0)
    condition = use_side1.ir_value(loc=loc, ip=ip)
    selected = [
        arith.select(condition, value1, value0, loc=loc, ip=ip)
        for value0, value1 in zip(values0, values1, strict=True)
    ]
    return new_from_mlir_values(side0, selected)
