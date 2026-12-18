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

Compilation and launch of the INT8 x BF16 screen GEMM.

The GEMM computes ``Y[m, v] = bf16(sum_d codes[v, d] * hidden[m, d])`` with
FP32 accumulation. In CuTe terms A is the code tensor (V, D), B the hidden
states (M, D) and C the output (V, M) stored with V contiguous, which is a
row-major [M, V] tensor.
"""

from typing import Tuple

import torch

# Width of the hidden-state tile of the MMA. The smallest tile that holds the
# batch gives the fewest wasted columns.
_BATCH_TILES = (32, 64, 96, 128)
_COMPILED = {}


def screen_tile(batch: int) -> Tuple[Tuple[int, int, int], Tuple[int, int], bool]:
    """MMA tile, cluster shape and 2-CTA flag for a batch of ``batch`` rows."""
    tile = next((t for t in _BATCH_TILES if batch <= t), None)
    if tile is None:
        raise ValueError(f"batch width {batch} exceeds {_BATCH_TILES[-1]}")
    if tile == 32:
        return (128, 32, 128), (1, 1), False
    return (256, tile, 128), (2, 1), True


class ScreenGemm:
    """One compiled screen GEMM bound to its three tensors.

    CuTe views of the operands are built here, outside CUDA graph capture, so
    a call only launches the kernel. The caller therefore keeps ``codes``,
    ``hidden`` and ``out`` at fixed addresses for the lifetime of the object.
    """

    def __init__(self, codes: torch.Tensor, hidden: torch.Tensor, out: torch.Tensor):
        import cuda.bindings.driver as cuda
        import cutlass
        import cutlass.cute as cute
        import cutlass.utils as cutlass_utils
        import cutlass.utils.mixed_input_helpers as mixed_input_helpers
        from cutlass.cute.runtime import from_dlpack

        from .screen_sm100 import MixedInputGemmKernel

        vocab, depth = codes.shape
        batch = hidden.shape[0]
        if out.shape != (batch, vocab) or hidden.shape[1] != depth:
            raise ValueError("screen operands do not match")
        tile, cluster, two_cta = screen_tile(batch)
        if not MixedInputGemmKernel.can_implement(
            (vocab, batch, depth, 1),
            cutlass.Int8,
            cutlass.BFloat16,
            cutlass.BFloat16,
            "k",
            "k",
            "m",
            0,
            0,
            tile,
            cluster,
            two_cta,
            True,
        ):
            raise ValueError(
                f"the screen GEMM does not support vocabulary {vocab}, "
                f"batch {batch}, hidden size {depth}"
            )
        self._cuda = cuda
        # (V, D, 1) and (M, D, 1) with D contiguous; (V, M, 1) with V contiguous.
        a = codes.view(1, vocab, depth).permute(1, 2, 0)
        b = hidden.view(1, batch, depth).permute(1, 2, 0)
        c = out.view(1, batch, vocab).permute(2, 1, 0)
        self._a = from_dlpack(a, assumed_align=16).mark_layout_dynamic(leading_dim=1)
        self._b = from_dlpack(b, assumed_align=16).mark_layout_dynamic(leading_dim=1)
        self._c = (
            from_dlpack(c, assumed_align=16)
            .mark_layout_dynamic(leading_dim=0)
            .mark_compact_shape_dynamic(
                mode=0,
                stride_order=(2, 1, 0),
                divisibility=mixed_input_helpers.get_divisibility(vocab),
            )
        )
        # Scale granularity (0, 0) selects convert-only mode: the codes are
        # converted to BF16 and multiplied without a scale tensor.
        kernel = MixedInputGemmKernel(
            0, 0, cutlass.Float32, two_cta, tile, cluster, True, False
        )
        clusters = cutlass_utils.HardwareInfo().get_max_active_clusters(
            cluster[0] * cluster[1]
        )
        # The operand layouts are dynamic, so one compiled function serves
        # every vocabulary, batch and hidden size that uses this tile.
        key = (tile, cluster, two_cta, clusters)
        if key not in _COMPILED:
            _COMPILED[key] = cute.compile(
                kernel, self._a, None, self._b, self._c, clusters, self._stream()
            )
        self._fn = _COMPILED[key]
        self.tile = tile

    def _stream(self):
        return self._cuda.CUstream(torch.cuda.current_stream().cuda_stream)

    def __call__(self) -> None:
        self._fn(self._a, None, self._b, self._c, self._stream())
