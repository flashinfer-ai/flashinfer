"""NVFP4 XQA split reduction with a fixed page table and changing KV lengths."""

import pytest
import torch

from flashinfer.decode import xqa_batch_decode_with_kv_cache
from flashinfer.utils import get_compute_capability
from tests.quantization.test_helpers.utils_fp4 import cast_from_fp4


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or get_compute_capability(torch.device("cuda")) != (12, 0),
    reason="NVFP4 XQA split pruning is specific to SM120",
)
@pytest.mark.parametrize(
    "dtype,kv_heads,group_size,page_size,layout",
    [
        (torch.bfloat16, 2, 4, 64, "NHD"),
        (torch.bfloat16, 4, 6, 64, "NHD"),
        (torch.float16, 2, 4, 16, "HND"),
        (torch.bfloat16, 2, 4, 32, "NHD"),
        (torch.float16, 2, 4, 128, "HND"),
    ],
)
@pytest.mark.parametrize("enable_pdl", [False, True])
@pytest.mark.parametrize("with_sinks", [False, True])
def test_xqa_nvfp4_split_replay(
    dtype, kv_heads, group_size, page_size, layout, enable_pdl, with_sinks
):
    torch.manual_seed(17)
    device = torch.device("cuda")
    batch, capacity, dim = 3, 8192, 256
    pages = capacity // page_size
    q = torch.randn(batch, kv_heads * group_size, dim, dtype=dtype, device=device)
    out = torch.empty_like(q)
    sinks = torch.randn(q.shape[1], device=device) + 4 if with_sinks else None
    lengths = torch.ones(batch, dtype=torch.int32, device=device)
    table = torch.arange(pages, dtype=torch.int32, device=device).repeat(batch, 1)
    workspace = torch.zeros(32 << 20, dtype=torch.uint8, device=device)
    shape = (pages, 2, page_size, kv_heads)
    kv = torch.randint(256, (*shape, dim // 2), dtype=torch.uint8, device=device)
    sf = torch.randint(4, 7, (*shape, dim // 16), dtype=torch.uint8, device=device) * 8
    ref_kv = cast_from_fp4(kv) * sf.view(torch.float8_e4m3fn).float().repeat_interleave(
        16, -1
    )
    if layout == "HND":
        kv = kv.transpose(2, 3).contiguous()
        sf = sf.transpose(2, 3).contiguous()

    def decode():
        xqa_batch_decode_with_kv_cache(
            q,
            kv,
            workspace,
            table,
            lengths,
            capacity,
            bmm1_scale=dim**-0.5,
            kv_layout=layout,
            kv_cache_sf=sf,
            out=out,
            enable_pdl=enable_pdl,
            sinks=sinks,
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        decode()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            decode()
    torch.cuda.current_stream().wait_stream(stream)

    # Cross the 256-token CTA boundary in both directions without clearing scratch.
    for sizes in ([1, 255, 256], [257, 1025, 8192], [4096, 256, 513], [1, 257, 255]):
        q.normal_()
        lengths.copy_(torch.tensor(sizes, device=device, dtype=torch.int32))
        table.copy_(table.roll(1, dims=1))
        out.fill_(torch.nan)
        graph.replay()
        if max(sizes) <= 256:
            # One tile per request should bypass the multi-CTA workspace entirely.
            assert not workspace.any()
        for i, n in enumerate(sizes):
            k, v = ref_kv[table[i]].unbind(1)
            k = k.flatten(0, 1)[:n].transpose(0, 1)
            v = v.flatten(0, 1)[:n].transpose(0, 1)
            query = q[i].float().view(kv_heads, group_size, dim)
            scores = query @ k.transpose(1, 2) * dim**-0.5
            if sinks is not None:
                scores = torch.cat((scores, sinks.view(kv_heads, group_size, 1)), -1)
            ref = (scores.softmax(-1)[..., :n] @ v).reshape_as(out[i])
            torch.testing.assert_close(out[i].float(), ref, atol=0.01, rtol=0.02)
