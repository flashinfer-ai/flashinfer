"""Static token-sparse MQA decode through trtllm_batch_decode_with_kv_cache(sparse_top_k=...)."""

from functools import partial

import pytest
import torch

from flashinfer.decode import trtllm_batch_decode_with_kv_cache
from flashinfer.utils import get_compute_capability
from tests.attention.test_helpers.test_helpers import tensor_at_unmapped_boundary

HEAD_DIM, TOKENS = 256, 8192


@pytest.mark.parametrize("top_k", [512, 2048])
@pytest.mark.parametrize("rows", [7, 300])
@pytest.mark.parametrize("heads", [2, 4, 5, 8, 12, 16, 24, 48, 96])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_token_sparse_matches_reference(rows, heads, dtype, top_k):
    if get_compute_capability(torch.device("cuda"))[0] != 10:
        pytest.skip("trtllm-gen token-sparse cubins are SM100/SM103")
    generator = torch.Generator(device="cuda").manual_seed(rows * heads)
    randn = partial(torch.randn, device="cuda", generator=generator)
    kv, q = randn(TOKENS, 2 * HEAD_DIM), randn(rows, heads, HEAD_DIM).to(dtype)
    # Short counts around the KV tile (128) and the top-k, and a full row.
    lengths = (1, 5, 127, 128, 129, top_k - 1, top_k)
    counts = torch.tensor([lengths[r % len(lengths)] for r in range(rows)]).int().cuda()
    order = torch.rand(rows, TOKENS, device="cuda", generator=generator).argsort(-1)
    slots = order[:, :top_k].int()
    slots.masked_fill_(torch.arange(top_k).cuda() >= counts[:, None], -1)
    kv[~torch.isin(torch.arange(TOKENS).cuda(), slots)] = 300.0  # reading one shows
    kv = kv.to(dtype)
    k, v = kv.view(-1, 1, 1, 2 * HEAD_DIM).split(HEAD_DIM, dim=-1)  # views of one row
    table = torch.stack([slots, slots], dim=1)  # the K list and the V list
    out = torch.empty(rows, heads, HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    workspace = torch.zeros(128 << 20, dtype=torch.uint8, device="cuda")
    counter = torch.zeros(1 << 20, dtype=torch.uint8, device="cuda")
    run = partial(
        trtllm_batch_decode_with_kv_cache, q, (k, v), workspace, table, counts
    )
    run = partial(run, top_k, bmm1_scale=HEAD_DIM**-0.5, out=out, backend="trtllm-gen")
    run = partial(run, sparse_top_k=top_k, multi_ctas_kv_counter_buffer=counter)

    def check() -> None:  # FP8 also rounds the probabilities to E4M3 before P.V
        selected = kv.float()[table[:, 0].long().clamp(min=0)]
        logits = torch.einsum("rhd,rkd->rhk", q.float(), selected[..., :HEAD_DIM])
        logits.masked_fill_(table[:, None, 0] < 0, float("-inf"))
        expected = (logits * HEAD_DIM**-0.5).softmax(-1) @ selected[..., HEAD_DIM:]
        tolerance = 1e-1 if dtype == torch.float8_e4m3fn else 1e-2
        torch.testing.assert_close(
            out.float(), expected, atol=tolerance, rtol=tolerance
        )

    for _ in range(2):  # the second run reuses the split-KV semaphores
        run(uses_shared_paged_kv_idx=False)
        check()
        table.copy_(table.flip(0))  # row r takes the last but r-th selection and count
        counts.copy_(counts.flip(0))


def test_token_sparse_rejects_unsupported() -> None:
    """More than one KV head (the kernels have no head stride), a sliding window,
    attention sinks and head dim 512 (which selects the MLA kernels) are refused,
    not run."""
    if get_compute_capability(torch.device("cuda"))[0] != 10:
        pytest.skip("trtllm-gen token-sparse cubins are SM100/SM103")
    top_k, rows = 512, 4
    q = torch.zeros(rows, 8, HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    table = torch.zeros(rows, 2, top_k, dtype=torch.int32, device="cuda")
    counts = torch.full((rows,), top_k, dtype=torch.int32, device="cuda")
    workspace = torch.zeros(128 << 20, dtype=torch.uint8, device="cuda")

    def run(kv_heads=1, **kwargs):
        kv = torch.zeros(
            TOKENS, kv_heads, 1, 2 * HEAD_DIM, dtype=torch.bfloat16, device="cuda"
        )
        k, v = kv.split(HEAD_DIM, dim=-1)
        trtllm_batch_decode_with_kv_cache(
            q,
            (k, v),
            workspace,
            table,
            counts,
            top_k,
            bmm1_scale=1.0,
            backend="trtllm-gen",
            sparse_top_k=top_k,
            uses_shared_paged_kv_idx=False,
            **kwargs,
        )

    with pytest.raises(ValueError, match="one KV head"):
        run(kv_heads=2)
    with pytest.raises(
        ValueError, match="neither a sliding window nor attention sinks"
    ):
        run(window_left=127)
    with pytest.raises(
        ValueError, match="neither a sliding window nor attention sinks"
    ):
        run(sinks=torch.zeros(8, device="cuda"))
    with pytest.raises(ValueError, match="head dim 512 is MLA's"):
        kv = torch.zeros(TOKENS, 1, 1, 1024, dtype=torch.bfloat16, device="cuda")
        trtllm_batch_decode_with_kv_cache(
            q.new_zeros(rows, 8, 512),
            kv.split(512, dim=-1),
            workspace,
            table,
            counts,
            top_k,
            bmm1_scale=1.0,
            backend="trtllm-gen",
            sparse_top_k=top_k,
            uses_shared_paged_kv_idx=False,
        )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("layout", ["split", "separate", "interleaved"])
def test_token_sparse_small_kv_cache(dtype, layout) -> None:
    """Token-sparse MQA with -1 indices must not fault when K/V pools are under 128 KiB."""
    if get_compute_capability(torch.device("cuda")) not in ((10, 0), (10, 3)):
        pytest.skip("trtllm-gen token-sparse cubins are SM100/SM103")
    torch.manual_seed(42)
    rows, heads, top_k = 7, 16, 512
    # Choose token counts strictly under 128 KiB per pool. For separate D256
    # pools, 160 BF16 rows or 320 FP8 rows is 80 KiB (< 128 KiB), while a doubled
    # 2*N pool count would declare 160 KiB (>= 128 KiB, large class) and still fault.
    if layout == "separate":
        num_tokens = 160 if dtype == torch.bfloat16 else 320
    else:
        num_tokens = 64
    counts = torch.tensor([1, 5, 17, 31, 48, 63, num_tokens], dtype=torch.int32).cuda()
    slots = torch.full((rows, top_k), -1, dtype=torch.int32, device="cuda")
    for r, c in enumerate(counts.tolist()):
        slots[r, :c] = torch.arange(c, dtype=torch.int32, device="cuda")
    query = (torch.randn(rows, heads, HEAD_DIM, device="cuda") * 0.25).to(dtype)
    workspace = torch.zeros(128 << 20, dtype=torch.uint8, device="cuda")
    counter = torch.zeros(1 << 20, dtype=torch.uint8, device="cuda")

    def run(kv_pair, table):
        out = torch.empty(rows, heads, HEAD_DIM, dtype=torch.bfloat16, device="cuda")
        trtllm_batch_decode_with_kv_cache(
            query,
            kv_pair,
            workspace,
            table,
            counts,
            top_k,
            bmm1_scale=HEAD_DIM**-0.5,
            out=out,
            backend="trtllm-gen",
            sparse_top_k=top_k,
            uses_shared_paged_kv_idx=False,
            multi_ctas_kv_counter_buffer=counter,
        )
        return out

    if layout == "split":
        table = torch.stack([slots, slots], dim=1)
        with tensor_at_unmapped_boundary((num_tokens, 1, 1, 2 * HEAD_DIM), dtype) as kv:
            kv.copy_((torch.randn(kv.shape, device="cuda") * 0.25).to(dtype))
            k, v = kv.split(HEAD_DIM, dim=-1)
            out = run((k, v), table)
            k_ref, v_ref = kv.clone().split(HEAD_DIM, dim=-1)
            expected = run((k_ref, v_ref), table)
    elif layout == "separate":
        table = torch.stack([slots, slots], dim=1)
        with (
            tensor_at_unmapped_boundary((num_tokens, 1, 1, HEAD_DIM), dtype) as k,
            tensor_at_unmapped_boundary((num_tokens, 1, 1, HEAD_DIM), dtype) as v,
        ):
            k.copy_((torch.randn(k.shape, device="cuda") * 0.25).to(dtype))
            v.copy_((torch.randn(v.shape, device="cuda") * 0.25).to(dtype))
            out = run((k, v), table)
            expected = run((k.clone(), v.clone()), table)
    else:
        # Interleaved single pool [2 * num_tokens, 1, 1, HEAD_DIM] shared by K and V.
        k_slots = torch.where(slots >= 0, 2 * slots, slots)
        v_slots = torch.where(slots >= 0, 2 * slots + 1, slots)
        table = torch.stack([k_slots, v_slots], dim=1)
        with tensor_at_unmapped_boundary((2 * num_tokens, 1, 1, HEAD_DIM), dtype) as kv:
            kv.copy_((torch.randn(kv.shape, device="cuda") * 0.25).to(dtype))
            out = run((kv, kv), table)
            kv_ref = kv.clone()
            expected = run((kv_ref, kv_ref), table)

    torch.testing.assert_close(out, expected, rtol=0, atol=0)
