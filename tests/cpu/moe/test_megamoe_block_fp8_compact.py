"""Check that logical-width block-FP8 plans use a distinct JIT key."""

from dataclasses import replace

import pytest

from flashinfer.jit.megamoe import get_megamoe_sm90_mxfp4_uri
from flashinfer.megamoe import select_mxfp4_fused_plan


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "logical,physical,intermediate", [(1024, 1536, 768), (1536, 3072, 1536)]
)
def test_block_fp8_compact_jit_key(logical, physical, intermediate):
    plan = select_mxfp4_fused_plan(
        78,
        16,
        512,
        12,
        physical,
        intermediate,
        1024,
        1,
        weight_tile_bytes=16512,
        num_nodes=2,
        force_no_swap_ab=True,
    )
    args = (plan, 78, 16, 1024, 512, 12, physical, intermediate, 10.0, True)
    options = dict(num_nodes=2, weight_tile_bytes=16512, hpc_blockwise=True)
    padded = get_megamoe_sm90_mxfp4_uri(*args, **options)
    compact = get_megamoe_sm90_mxfp4_uri(*args, **options, hpc_logical_hidden=logical)
    assert compact == f"{padded}_logicalh{logical}"

    for bad_width in (logical - 128, physical):
        with pytest.raises(ValueError, match="logical-H weights"):
            get_megamoe_sm90_mxfp4_uri(*args, **options, hpc_logical_hidden=bad_width)
    with pytest.raises(ValueError, match="logical-H weights"):
        get_megamoe_sm90_mxfp4_uri(
            replace(plan, block_m=32),
            *args[1:],
            **options,
            hpc_logical_hidden=logical,
        )
