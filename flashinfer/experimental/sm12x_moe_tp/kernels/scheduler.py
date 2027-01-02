# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Column-band worklist traversal over shared SM12x scheduler components."""

import cutlass
import cutlass.cute as cute
from cutlass import Int32
from cutlass.cutlass_dsl import extract_mlir_values, new_from_mlir_values
from ....utils import ceil_div
from ....fused_moe.cute_dsl.blackwell_sm12x._moe_utils.moe_scheduler import (
    MoeWorkTile,
    MoeSchedProducer,
    MoeSchedConsumer,
)

__all__ = [
    "MoeWorkTile",
    "MoeSchedProducer",
    "MoeSchedConsumer",
    "MoeColumnTileScheduler",
]


class MoeColumnTileScheduler:
    """Map nonempty worklist tasks to logical tiles in column-band order."""

    def __init__(
        self,
        bm,
        band_columns,
        total_blocks,
        band_work,
        band_divisor,
        last_band,
        tail_divisor,
    ):
        self.m_shift = bm.bit_length() - 1
        self.band_columns = band_columns
        self.band_shift = band_columns.bit_length() - 1
        self.total_blocks = total_blocks
        self.band_work = band_work
        self.band_divisor = band_divisor
        self.last_band = last_band
        self.tail_divisor = tail_divisor

    @staticmethod
    def create(bm, num_groups, num_n_blocks, band_columns):
        assert bm > 0 and bm & (bm - 1) == 0
        assert band_columns > 0 and band_columns & (band_columns - 1) == 0
        band_work = num_groups * Int32(band_columns)
        band_divisor = cute.FastDivmodDivisorV2(band_work)
        last_band = ceil_div(num_n_blocks, band_columns) - Int32(1)
        tail_columns = num_n_blocks - last_band * band_columns
        tail_divisor = cute.FastDivmodDivisorV2(tail_columns)
        return MoeColumnTileScheduler(
            bm,
            band_columns,
            num_groups * num_n_blocks,
            band_work,
            band_divisor,
            last_band,
            tail_divisor,
        )

    def __extract_mlir_values__(self):
        vals = []
        for f in (
            self.total_blocks,
            self.band_work,
            self.band_divisor,
            self.last_band,
            self.tail_divisor,
        ):
            vals.extend(extract_mlir_values(f))
        return vals

    def __new_from_mlir_values__(self, values):
        fields = [
            self.total_blocks,
            self.band_work,
            self.band_divisor,
            self.last_band,
            self.tail_divisor,
        ]
        new_fields, i = [], 0
        for f in fields:
            w = len(extract_mlir_values(f))
            new_fields.append(new_from_mlir_values(f, values[i : i + w]))
            i += w
        return MoeColumnTileScheduler(1 << self.m_shift, self.band_columns, *new_fields)

    @cute.jit
    def get_work_tile(self, task, offsets: cute.Tensor, worklist: cute.Tensor):
        band = task // self.band_divisor
        within = task - band * self.band_work
        widx, column_in_band = Int32(0), Int32(0)
        if band == self.last_band:
            widx, column_in_band = divmod(within, self.tail_divisor)
        else:
            widx = within >> self.band_shift
            column_in_band = within & (self.band_columns - 1)
        expert, r0, rows = worklist[0, widx], worklist[1, widx], worklist[2, widx]
        begin = offsets[expert]
        return MoeWorkTile(
            (r0 - begin) >> self.m_shift,
            band * self.band_columns + column_in_band,
            expert,
            begin,
            r0 + rows,
            Int32(1),
        )

    @staticmethod
    @cute.jit
    def get_band_completion(
        task,
        n_block,
        num_groups,
        num_n_blocks,
        band_columns: cutlass.Constexpr,
        grid_dim_x,
    ):
        band = n_block >> (band_columns.bit_length() - 1)
        columns = min(Int32(band_columns), num_n_blocks - band * band_columns)
        band_end = num_groups * min((band + Int32(1)) * band_columns, num_n_blocks)
        next_task = task + Int32(grid_dim_x)
        participants = min(Int32(grid_dim_x), num_groups * columns)
        return next_task, band, participants, next_task >= band_end
