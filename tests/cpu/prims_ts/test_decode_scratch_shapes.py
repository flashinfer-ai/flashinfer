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

import pytest


@pytest.mark.cpu_only
@pytest.mark.parametrize("tile_size_q", [64, 128])
@pytest.mark.parametrize(
    ("kv_dtype", "runtime_split_kv"),
    [
        ("Float4E2M1FN", False),
        ("Float4E2M1FN", True),
        ("Float8E4M3FN", False),
    ],
)
def test_water_filled_partials_do_not_constrain_counter_batch(
    monkeypatch, tile_size_q, kv_dtype, runtime_split_kv
):
    import cutlass
    import cutlass.cute as cute

    from flashinfer.attention.prims_ts.variants.decode.kernel.config import (
        FmhaDecodeConfig,
    )
    from flashinfer.attention.prims_ts.variants.decode.kernel.device import kv_transform
    from flashinfer.attention.prims_ts.variants.decode.launch import (
        decode_scratch_shapes,
    )

    kv_dtype = getattr(cutlass, kv_dtype)
    # Exercise the CUDA 13.2+ recipe without requiring a driver on the CPU lane.
    monkeypatch.setattr(kv_transform, "has_direct_bf16_fp4_fp8_cvt", lambda: True)
    cfg = FmhaDecodeConfig(
        headdim=256,
        tile_size_q=tile_size_q,
        use_keeps_mma_ab=True,
        use_q_token_kv_block_sparse_route=True,
        use_split_kv=True,
        splits_kv=5,
        max_splits_kv=5,
        runtime_split_kv=runtime_split_kv,
        use_separate_reduction_kernel=(
            kv_dtype == cutlass.Float4E2M1FN and not runtime_split_kv
        ),
        q_dtype=cutlass.BFloat16,
        k_dtype=kv_dtype,
        v_dtype=kv_dtype,
        out_dtype=cutlass.BFloat16,
    )
    kwargs = dict(num_qo_heads=8, num_kv_heads=2, head_dim=256, seq_len_q=1)
    runtime = decode_scratch_shapes(
        cfg, batch_size=1, requested_splits=5, wf_slot_floor=148, **kwargs
    )
    batch = cute.sym_int()
    partials, stats, counters = decode_scratch_shapes(cfg, batch_size=batch, **kwargs)
    if kv_dtype == cutlass.Float4E2M1FN and not runtime_split_kv:
        # The JIT must accept both batch 1 (counter) and batch 15 (partials).
        assert runtime[0][0] == 15 and runtime[2][0] == 1
        assert runtime[1] == runtime[0][:-1]
        assert len(stats) == len(partials) - 1
        assert partials[0] is not counters[0]
        assert partials[0] is stats[0]
    elif not runtime_split_kv:
        assert runtime[0][0] == runtime[2][0] == 1
        assert partials[0] is batch
    else:
        # Compact partials have a slot extent independent of logical batch.
        assert runtime[0][0] == 148
        assert partials[0] is not counters[0]
