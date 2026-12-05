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
"""CPU-only coverage for autotune mode selection on empty comm inputs."""

import types

import torch

from flashinfer.comm.mixed_comm import MixedCommHandler, MixedCommMode, MixedCommOp


def _handler_without_cuda():
    """Build the minimum handler state needed by the pure-Python selector."""
    handler = object.__new__(MixedCommHandler)
    handler.is_running = False  # __del__ reads this
    handler.autotune_base_bytes = 8192
    handler.autotune_max_coef = 15
    handler.para_info = types.SimpleNamespace(dp_size=2)
    handler.autotune_map = {
        op: [
            MixedCommMode.FUSED_OPT_WAITS_MC,
            MixedCommMode.FUSED_OPT_WAITS_UC,
            MixedCommMode.FUSED_OPT_BYTES1_MC,
        ]
        for op in MixedCommOp
    }
    return handler


def test_select_autotune_mode_empty_tensor():
    handler = _handler_without_cuda()
    empty = torch.empty((0, 4096), dtype=torch.bfloat16)

    for op in MixedCommOp:
        assert (
            handler.select_autotune_mode(op, empty) == MixedCommMode.FUSED_OPT_WAITS_MC
        )


def test_select_autotune_mode_non_empty_still_uses_byte_size():
    handler = _handler_without_cuda()
    op = MixedCommOp.ALLREDUCE

    at_base = torch.empty((1, 4096), dtype=torch.bfloat16)  # 8192 bytes
    above_base = torch.empty((4, 4096), dtype=torch.bfloat16)  # 32768 bytes

    assert handler.select_autotune_mode(op, at_base) == MixedCommMode.FUSED_OPT_WAITS_MC
    assert (
        handler.select_autotune_mode(op, above_base)
        == MixedCommMode.FUSED_OPT_BYTES1_MC
    )
