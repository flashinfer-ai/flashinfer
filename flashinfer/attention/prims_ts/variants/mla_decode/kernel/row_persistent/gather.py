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

"""TMA loads: Gather4 of 8 pool rows (KV gather warps) and a tiled row window (Q load warp)."""

import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import cpasync


@cute.jit
def gather8_rows(atom, tensor, target, idx8, barrier, width):
    gather_indices = cute.make_tensor(
        idx8.iterator, cute.make_layout((8, width), stride=(1, 0))
    )
    dst, src, coords = cpasync.tma_partition(
        atom,
        0,
        cute.make_layout(1),
        cute.group_modes(target, 0, 2),
        [
            cute.zipped_divide(tensor, (8, width)),
            cute.zipped_divide(gather_indices, (8, width)),
        ],
    )
    cute.copy(atom, [src[None, (0, 0)], coords[None, (0, 0)]], dst, tma_bar_ptr=barrier)


@cute.jit
def tma_load_rows(
    atom, coords, smem, row0, rows: cutlass.Constexpr, cols: cutlass.Constexpr, barrier
):
    window = cute.domain_offset((row0, 0), coords)
    dst, src = cpasync.tma_partition(
        atom,
        0,
        cute.make_layout(1),
        cute.group_modes(smem, 0, 2),
        cute.zipped_divide(window, (rows, cols)),
    )
    cute.copy(atom, src[None, (0, 0)], dst, tma_bar_ptr=barrier)
