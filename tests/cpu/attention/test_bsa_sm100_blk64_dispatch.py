import pytest
import torch
from torch._functorch import config as functorch_config
from torch._subclasses.fake_tensor import FakeTensorMode

pytest.importorskip("cutlass")

from flashinfer.cute_dsl.sparse import bsa_attn_sm100_blk64 as blk64


@pytest.mark.cpu_only
@pytest.mark.parametrize("backend", ["cute", "auto"])
def test_blk64_rejects_zero_softmax_scale(backend):
    qkv = torch.empty((1, 1, 4, 128), dtype=torch.float8_e4m3fn)
    index = torch.zeros((1, 4, 1, 1), dtype=torch.int32)
    qk_scale = torch.ones((1, 4, 1))

    with pytest.raises(ValueError, match="softmax_scale must be nonzero"):
        blk64.bsa_attn_sm100_blk64_fwd(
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


@pytest.mark.cpu_only
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_blk64_fake_mode_accepts_preallocated_output(monkeypatch, dtype):
    # Stand in for an already-compiled SM100 kernel. The dispatch and tensor
    # operations below still run through strict FakeTensor mode.
    cache_key = ("fake_tensor_test",)
    monkeypatch.setattr(blk64, "_get_device_arch", lambda _: 100)
    monkeypatch.setattr(
        blk64, "dynamic_tensors_compile_key", lambda *args, **kwargs: cache_key
    )
    monkeypatch.setattr(blk64, "_sm100_blk64_compile_cache", {cache_key: None})

    with (
        functorch_config.patch(fake_tensor_allow_unsafe_data_ptr_access=False),
        FakeTensorMode(),
    ):
        shape = (1, 1, 4, 128)
        device = "cuda:0"
        qkv = torch.empty(shape, dtype=dtype, device=device)
        index = torch.zeros((1, 4, 1, 1), dtype=torch.int32, device=device)
        out = torch.empty(shape, dtype=torch.bfloat16, device=device)
        scales = {}
        if dtype == torch.float8_e4m3fn:
            scale = torch.ones((1, 4, 1), device=device)
            scales = {
                "q_scale": scale,
                "k_scale": scale,
                "v_scale": torch.ones((4, 128), device=device),
            }

        result, lse = blk64.bsa_attn_sm100_blk64_fwd(
            qkv, qkv, qkv, index, 1, out=out, use_clc=False, backend="cute", **scales
        )

    assert result is out
    assert lse is None
