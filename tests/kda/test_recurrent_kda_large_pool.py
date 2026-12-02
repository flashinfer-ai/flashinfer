"""Decode on state pools and caches addressed 2**31 or more elements past the base."""

import pytest
import torch

from flashinfer.utils import is_sm100a_supported

try:
    from flashinfer import recurrent_kda
    from flashinfer.kda_decode import _RECURRENT_KDA_AVAILABLE

    _has_recurrent_kda = _RECURRENT_KDA_AVAILABLE
except ImportError:
    recurrent_kda = None
    _has_recurrent_kda = False


K = 128
H = 96
# First slot that lies wholly past 2**31 elements: ceil(2**31 / (96 * 128 * 128)).
FIRST_SLOT_PAST_INT32 = -(-(2**31) // (H * K * K))
assert FIRST_SLOT_PAST_INT32 == 1366


@pytest.fixture(autouse=True)
def _require_recurrent_kda():
    if not torch.cuda.is_available():
        pytest.skip("Recurrent KDA requires CUDA")
    if not is_sm100a_supported(torch.device("cuda")):
        pytest.skip("Recurrent KDA requires SM100a (Blackwell)")
    if not _has_recurrent_kda:
        pytest.skip("recurrent_kda kernel not available (missing cutlass DSL deps)")


def _skip_if_low_vram(required_bytes):
    free, _ = torch.cuda.mem_get_info()
    if free < required_bytes + (2 << 30):
        pytest.skip(
            f"needs {required_bytes / 2**30:.1f} GiB of free device memory, "
            f"{free / 2**30:.1f} GiB available"
        )


def _run(pool, slots, inputs, num_sequences, num_tokens):
    q, k, v, g, beta, nat = inputs
    total = num_sequences * num_tokens
    cu = torch.arange(0, total + 1, num_tokens, dtype=torch.int32, device="cuda")
    out = torch.empty(1, total, H, K, dtype=torch.bfloat16, device="cuda")
    spec = {}
    if num_tokens > 1:
        slots = slots.reshape(num_sequences, num_tokens)
        spec = dict(num_spec_tokens=num_tokens - 1, num_accepted_tokens=nat)
    recurrent_kda(
        q,
        k,
        v,
        g,
        beta,
        initial_state=pool,
        cu_seqlens=cu,
        ssm_state_indices=slots.contiguous(),
        use_qk_l2norm_in_kernel=True,
        output=out,
        **spec,
    )
    torch.cuda.synchronize()
    return out


@pytest.mark.parametrize(
    ("num_sequences", "num_tokens", "state_dtype"),
    [
        pytest.param(1, 1, torch.bfloat16, id="grouped-t1-bf16"),
        pytest.param(2, 4, torch.bfloat16, id="grouped-spec-t4-bf16"),
        pytest.param(2, 4, torch.float32, id="grouped-spec-t4-fp32"),
        pytest.param(2, 1, torch.bfloat16, id="one-warp-t1-bf16"),
    ],
)
def test_decode_slots_past_int32_elements(num_sequences, num_tokens, state_dtype):
    """Slots past 2**31 elements must match the same call on a small pool."""
    total = num_sequences * num_tokens
    slot0 = FIRST_SLOT_PAST_INT32
    element_size = torch.empty((), dtype=state_dtype).element_size()
    _skip_if_low_vram((slot0 + total) * H * K * K * element_size)

    gen = torch.Generator(device="cpu").manual_seed(20261202)

    def r(*shape):
        return torch.randn(*shape, generator=gen).to(torch.bfloat16).cuda()

    q, k, v = r(1, total, H, K), r(1, total, H, K), r(1, total, H, K)
    g = (-torch.rand(1, total, H, K, generator=gen)).to(torch.bfloat16).cuda()
    beta = torch.rand(1, total, H, generator=gen).to(torch.bfloat16).cuda()
    nat = (torch.arange(num_sequences, dtype=torch.int32) % num_tokens + 1).cuda()
    inputs = (q, k, v, g, beta, nat)
    rows = (0.1 * torch.randn(total, H, K, K, generator=gen)).to(state_dtype).cuda()

    small = rows.clone()
    expected = _run(
        small,
        torch.arange(total, dtype=torch.int32, device="cuda"),
        inputs,
        num_sequences,
        num_tokens,
    )

    pool = torch.zeros(slot0 + total, H, K, K, dtype=state_dtype, device="cuda")
    pool[slot0:].copy_(rows)
    assert slot0 * pool.stride(0) >= 2**31
    actual = _run(
        pool,
        torch.arange(slot0, slot0 + total, dtype=torch.int32, device="cuda"),
        inputs,
        num_sequences,
        num_tokens,
    )

    assert torch.equal(actual, expected)
    assert torch.equal(pool[slot0:], small)
    assert not bool(pool[:slot0].any())


@pytest.mark.parametrize(
    ("num_sequences", "num_tokens", "heads"),
    [
        pytest.param(65536, 2, 1, id="sequences-past-grid-limit"),
        pytest.param(43691, 6, 64, id="token-elements-past-int32"),
    ],
)
def test_decode_rejects_sizes_past_kernel_limits(num_sequences, num_tokens, heads):
    """Calls the multi-token kernel cannot index raise instead of faulting."""
    total = num_sequences * num_tokens

    def row(*shape):
        return torch.zeros(1, 1, *shape, dtype=torch.bfloat16, device="cuda").expand(
            1, total, *shape
        )

    pool = torch.zeros(1, heads, K, K, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(ValueError, match="at most 65535 sequences"):
        recurrent_kda(
            row(heads, K),
            row(heads, K),
            row(heads, K),
            row(heads, K),
            row(heads),
            initial_state=pool,
            cu_seqlens=torch.arange(
                0, total + 1, num_tokens, dtype=torch.int32, device="cuda"
            ),
            ssm_state_indices=torch.full(
                (num_sequences, num_tokens), -1, dtype=torch.int32, device="cuda"
            ),
            num_spec_tokens=num_tokens - 1,
            use_qk_l2norm_in_kernel=True,
            output=row(heads, K),
        )


def test_frozen_verify_caches_past_int32_elements():
    """Verify caches written at slots past 2**31 cache elements match a small pool."""
    heads, num_tokens, batch = 1, 16, 2
    kg_slot = heads * num_tokens * 2 * K
    slot0 = -(-(2**31) // kg_slot)
    slots = slot0 + batch
    _skip_if_low_vram(
        slots * (heads * K * K * 2 + kg_slot * 2 + heads * num_tokens * K * 4)
    )

    gen = torch.Generator(device="cpu").manual_seed(20261203)

    def r(*shape):
        return torch.randn(*shape, generator=gen).to(torch.bfloat16).cuda()

    q, k, v = (r(batch, num_tokens, heads, K) for _ in range(3))
    g = (-torch.rand(batch, num_tokens, heads, K, generator=gen)).to(torch.bfloat16)
    g = g.cuda()
    beta = torch.rand(batch, num_tokens, heads, generator=gen).to(torch.bfloat16).cuda()
    rows = (0.1 * torch.randn(batch, heads, K, K, generator=gen)).to(torch.bfloat16)
    rows = rows.cuda()

    def run(pool, first_slot):
        n = pool.shape[0]
        corr = torch.zeros(n, heads, num_tokens, K, dtype=torch.float32, device="cuda")
        kg = torch.zeros(
            n, heads, num_tokens, 2 * K, dtype=torch.bfloat16, device="cuda"
        )
        out, _ = recurrent_kda(
            q,
            k,
            v,
            g,
            beta,
            initial_state_source=pool,
            initial_state_indices=torch.arange(
                first_slot, first_slot + batch, dtype=torch.int32, device="cuda"
            ),
            use_qk_l2norm_in_kernel=True,
            disable_state_update=True,
            correction_cache=corr,
            kg_cache=kg,
        )
        torch.cuda.synchronize()
        return out, corr, kg

    expected_out, expected_corr, expected_kg = run(rows, 0)
    assert bool(expected_corr.any()) and bool(expected_kg.any())

    pool = torch.empty(slots, heads, K, K, dtype=torch.bfloat16, device="cuda")
    pool[slot0:].copy_(rows)
    out, corr, kg = run(pool, slot0)

    assert slot0 * kg.stride(0) >= 2**31
    assert torch.equal(out, expected_out)
    assert torch.equal(kg[slot0:], expected_kg)
    assert torch.equal(corr[slot0:], expected_corr)
    assert not bool(kg[:slot0].any())
    assert not bool(corr[:slot0].any())
