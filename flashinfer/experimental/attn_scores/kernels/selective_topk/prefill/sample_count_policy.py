# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Map each sampled GEMM row to a key in its stratum."""

import cutlass
import cutlass.cute as cute
from .policy_qwen import sample_hash_u32


@cute.jit
def stratified_sample_key(
    pos, seed, lower, upper, samples, fixed_samples: cutlass.Constexpr = 0
):
    width = cutlass.Int64(max(1, upper - lower))
    lo = cutlass.Int64(pos) * width
    hi = cutlass.Int64(pos + 1) * width
    if cutlass.const_expr(fixed_samples > 0):
        begin, finish = (
            cutlass.Int32(lo // fixed_samples),
            cutlass.Int32(hi // fixed_samples),
        )
    else:
        shift = 31 - cutlass.Int32(cute.arch.clz(cutlass.Uint32(samples)))
        begin, finish = cutlass.Int32(lo >> shift), cutlass.Int32(hi >> shift)
    h = sample_hash_u32(pos, seed)
    offset = begin + cutlass.Int32(
        (cutlass.Uint64(h) * cutlass.Uint64(max(1, finish - begin))) >> 32
    )
    return max(cutlass.Int32(0), min(upper - 1, lower + offset))


def sampler_reference_policy(attrs):
 """Position and proposal routines used by the FP8 sampler's active branches."""
 heads=attrs['num_heads']
 return dict(shape_keys=heads in (4,32),coverage=4 if heads==32 else 8,
             parallel_proposal=heads==64,
             extend_short=heads==32 and not attrs.get('glm_short_quantile',False))
