"""Paged context must read each cache using its own tensor strides."""

import pytest
import torch

from flashinfer.prefill import trtllm_batch_context_with_kv_cache

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="requires SM100 or SM103",
)


def test_context_advertises_independent_cache_strides():
    from flashinfer.prefill import trtllm_context_supports_independent_kv_strides

    assert trtllm_context_supports_independent_kv_strides()


@pytest.mark.parametrize(
    "dim,hkv,hq", [(64, 2, 8), (128, 4, 16), (256, 1, 3), (256, 1, 6)]
)
@pytest.mark.parametrize("shared", [False, True])
def test_context_independent_kv_strides(dim, hkv, hq, shared):
    p, pages, qlen, b = 64, 8, 8, 2
    dev, fp8 = "cuda", torch.float8_e4m3fn
    rng = torch.Generator(device=dev).manual_seed(1234)
    shape = (pages, hkv, p, dim)
    ts = dim if dim == 64 else dim + 16
    hs = p * ts + 64
    ps = hkv * hs + 256

    # Poison extra backing bytes. Reading V with K's larger stride must be
    # numerically wrong but still in bounds, even on the unpatched launcher.
    def cache(strides, poison):
        storage = torch.full((pages * ps,), poison, device=dev, dtype=fp8)
        x = storage.as_strided(shape, strides)
        x.copy_(torch.randn(shape, device=dev, generator=rng))
        return x

    k = cache((ps, hs, ts, 1), 9)
    v = cache((hkv * p * dim, p * dim, dim, 1), -11)
    q = torch.randn((b * qlen, hq, dim), device=dev, generator=rng).to(fp8)
    kt = torch.tensor([[3, 7], [1, 6]], device=dev, dtype=torch.int32)
    vt = kt if shared else kt.flip((0, 1))
    table = kt if shared else torch.stack((kt, vt), dim=1)
    lens = torch.tensor([91, 123], device=dev, dtype=torch.int32)
    ptr = torch.arange(b + 1, device=dev, dtype=torch.int32) * qlen
    kvptr = torch.tensor([0, 91, 214], device=dev, dtype=torch.int32)
    ws = torch.empty(128 << 20, device=dev, dtype=torch.uint8)

    def attend(keys, values):
        return trtllm_batch_context_with_kv_cache(
            query=q,
            kv_cache=(keys, values),
            workspace_buffer=ws,
            block_tables=table,
            seq_lens=lens,
            max_q_len=qlen,
            max_kv_len=2 * p,
            batch_size=b,
            bmm1_scale=dim**-0.5,
            bmm2_scale=1.0,
            cum_seq_lens_q=ptr,
            cum_seq_lens_kv=kvptr,
            out_dtype=torch.bfloat16,
            kv_layout="HND",
            uses_shared_paged_kv_idx=shared,
        )

    reference = attend(k.contiguous(), v.contiguous())
    observed = attend(k, v)
    torch.testing.assert_close(observed, reference, rtol=0, atol=0)
