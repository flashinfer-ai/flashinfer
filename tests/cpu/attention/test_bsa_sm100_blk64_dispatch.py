import pytest
import torch

pytest.importorskip("cutlass")

from flashinfer.cute_dsl.sparse.bsa_attn_sm100_blk64 import bsa_attn_sm100_blk64_fwd


@pytest.mark.cpu_only
@pytest.mark.parametrize("backend", ["cute", "auto"])
def test_blk64_rejects_zero_softmax_scale(backend):
    qkv = torch.empty((1, 1, 4, 128), dtype=torch.float8_e4m3fn)
    index = torch.zeros((1, 4, 1, 1), dtype=torch.int32)
    qk_scale = torch.ones((1, 4, 1))

    with pytest.raises(ValueError, match="softmax_scale must be nonzero"):
        bsa_attn_sm100_blk64_fwd(
            qkv,
            qkv,
            qkv,
            index,
            1,
            q_scale=qk_scale,
            k_scale=qk_scale,
            v_scale=torch.ones((4, 128)),
            softmax_scale=0.0,
            backend=backend,
        )
