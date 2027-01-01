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

"""

import triton
import triton.language as tl


@triton.jit
def _reduce8(x, weights, indices, dst, BLOCK: tl.constexpr):
    token = tl.program_id(1)
    cols = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.full((BLOCK,), 0.0, tl.float32)
    for slot in tl.static_range(8):
        row = token * 8 + slot
        # GEMM2 already writes expanded rows. The index only indicates
        # validity; masked rows can contain uninitialized data.
        valid = tl.load(indices + row) >= 0
        value = tl.load(x + row * 4096 + cols, valid, 0.0).to(tl.float32)
        # A skipped slot must preserve either sign of zero in acc. Use
        # (+0) * (-1) so the FMA adds -0 (a -0 literal can fold to +0).
        weight = tl.load(weights + row, valid, -1.0)
        acc = tl.fma(value, weight, acc)
    tl.store(dst + token * 4096 + cols, acc)


def launch(x, weights, indices, output):
    _reduce8[(16, output.shape[0])](
        x, weights, indices, output, 256, num_warps=4, enable_fp_fusion=True
    )
