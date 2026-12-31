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

"""SM12x Gated DeltaProduct decode and verification with per-token snapshots."""

from functools import partial
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from flashinfer import cake_gated_delta_product_mtp
from flashinfer.utils import get_compute_capability

decode = partial(cake_gated_delta_product_mtp, backend="triton_sm12x")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or get_compute_capability(torch.device("cuda")) not in ((12, 0), (12, 1)),
    reason="Triton GDP decode requires SM120 or SM121",
)


@pytest.fixture
def triton_kernel():
    pytest.importorskip("triton", minversion="3.9")


def _inputs(t, n, dtype=torch.float16, pool_dtype=torch.float32):
    generator = torch.Generator(device="cuda").manual_seed(760)

    def sample(*shape, dt=dtype):
        # Keep row padding in all the views, including the state pool.
        return torch.randn(
            *shape[:-1], shape[-1] + 8, device="cuda", dtype=dt, generator=generator
        )[..., : shape[-1]]

    return dict(
        q=sample(3, t, 2, 128).mul_(0.0625),
        k=sample(3, t, n, 2, 128).mul_(0.0625),
        v=sample(3, t, n, 2, 64),
        initial_state=sample(6 + 3 * t, 2, 64, 128, dt=pool_dtype),
        initial_state_indices=torch.tensor([2, 0, -1], device="cuda"),
        A_log=sample(2, dt=torch.float32).clamp_(-1, 1),
        a=sample(3, t, 2),
        dt_bias=sample(2, dt=torch.float32),
        b=sample(3, t, n, 2),
    )


def _reference(args):
    """Serial FP64 recurrence, with snapshot rounding confined to stores."""
    q, k, v, a, b = (args[key].double() for key in ("q", "k", "v", "a", "b"))
    read = args["initial_state_indices"].long()
    live = read >= 0
    pool = args["initial_state"].clone()
    touched = torch.zeros(len(pool), device=q.device, dtype=torch.bool)
    state = pool[read.clamp_min(0)].double()
    out = args.get("output")
    out = args["q"].new_zeros((*q.shape[:-1], 64)) if out is None else out.clone()
    decay = -args["A_log"].double().exp() * F.softplus(a + args["dt_bias"].double())
    alpha = decay.clamp_min(args.get("lower_bound", -torch.inf)).exp()
    scatter = args.get("ssm_state_indices")
    write = args.get("output_state_indices", read)

    def normalized(x):
        if args.get("use_qk_l2norm", True):
            return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)
        return x

    for t in range(q.size(1)):
        state *= alpha[:, t, :, None, None]
        for j in range(k.size(2)):
            key = normalized(k[:, t, j])
            error = v[:, t, j] - torch.einsum("bhvk,bhk->bhv", state, key)
            update = error * b[:, t, j].sigmoid().unsqueeze(-1)
            state += torch.einsum("bhv,bhk->bhvk", update, key)
        y = torch.einsum("bhvk,bhk->bhv", state, normalized(q[:, t]))
        out[live, t] = (y[live] * args.get("scale", 128**-0.5)).to(out.dtype)
        if args.get("disable_state_update") or (scatter is None and t + 1 < q.size(1)):
            continue
        dst = write if scatter is None else scatter[:, t]
        mask = live & (dst >= 0)
        touched[dst[mask]] = True
        pool[dst[mask]] = state[mask].to(pool.dtype)
    return out, pool, touched


def test_unsupported_triton_preserves_state():
    from packaging.version import Version

    triton = pytest.importorskip("triton")
    if Version(triton.__version__) >= Version("3.9"):
        pytest.skip("requires Triton < 3.9")
    args = _inputs(1, 1, pool_dtype=torch.float16)
    pool = args["initial_state"]
    before = pool.clone()
    with pytest.raises(RuntimeError, match=r"requires Triton >= 3\.9"):
        decode(**args)
    assert torch.equal(pool, before)


@pytest.mark.parametrize(
    "t,n,dtype,pool_dtype,mode",
    [
        (1, 1, torch.bfloat16, torch.float32, "inplace"),
        (3, 2, torch.float16, torch.float32, "write"),
        (5, 3, torch.bfloat16, torch.float16, "readonly"),
        (16, 4, torch.float16, torch.float16, "scatter"),
    ],
)
@pytest.mark.usefixtures("triton_kernel")
def test_decode_and_verify(t, n, dtype, pool_dtype, mode):
    args = _inputs(t, n, dtype, pool_dtype)
    if mode != "inplace":
        # This FP16 sentinel changes if the skipped row passes through BF16.
        args["output"] = torch.full(
            (3, t, 2, 72), 1.001, device="cuda", dtype=torch.float16
        )[..., :64]
    if mode == "write":
        args["output_state_indices"] = torch.tensor(
            [3, -1, 4], device="cuda", dtype=torch.int32
        )
        args["scale"] = 0.125
    elif mode == "readonly":
        args.update(disable_state_update=True, use_qk_l2norm=False, scale=0.25)
    elif mode == "scatter":
        args["initial_state_indices"] = args["initial_state_indices"].int()
        args["output_state_indices"] = torch.tensor([3, 4, 5], device="cuda")
        args["a"][0, 0, 0] = 100  # Force the log-decay clamp on the first snapshot.
        slots = torch.arange(6, 6 + 3 * t, device="cuda", dtype=torch.int32).view(3, t)
        slots[0, 1] = slots[1, -1] = -1
        args.update(ssm_state_indices=slots, lower_bound=-0.125)

    ref, after, touched = _reference(args)
    if mode == "scatter":
        # Rounding a snapshot must not feed the rounded state into the next token.
        twin = dict(
            args,
            initial_state=args["initial_state"].float(),
            output=args["output"].clone(),
        )
        twin_out, twin_pool = decode(**twin)
    out, pool = decode(**args)
    assert pool is args["initial_state"]
    if "output" in args:
        assert out is args["output"]
    if mode == "write":
        assert out[:2].count_nonzero() > 0
    assert torch.equal(out[2], ref[2])
    assert torch.equal(pool[~touched], after[~touched])
    torch.testing.assert_close(out, ref, rtol=torch.finfo(out.dtype).eps, atol=2e-6)
    torch.testing.assert_close(pool, after, rtol=torch.finfo(pool.dtype).eps, atol=3e-6)
    if mode == "scatter":
        assert torch.equal(out, twin_out)
        assert torch.equal(pool, twin_pool.half())


@pytest.mark.usefixtures("triton_kernel")
def test_stochastic_stores_match_philox_bits():
    # Reuse Cake's CPU model, without running any Cake device code. This seed
    # exposed a one-bit difference when FP32 contraction depended on the pool dtype.
    from tests.gdn import test_cake_gdp_decode as ref

    case = ref._make(
        3, 1, 4, 3, generator=ref._generator(120, 0), strided=True, guard_slots=True
    )
    case.read[1] = -1
    half, full = ref._fp16_twins(case)
    seed, rounds = 2**62 + 75, 16
    half.rand_seed = torch.tensor([seed], device="cuda")
    half.philox_rounds = rounds
    for twin in (half, full):
        args, kwargs = twin.arguments()
        decode(*args, **kwargs)
    slots, rows = zip(*ref._stores(half), strict=True)
    expected = ref._expected_fp16_bits(half, full, slots, rows, seed, rounds)
    actual = half.pool[list(slots)].cpu().view(torch.uint16)
    assert torch.equal(actual, torch.from_numpy(expected))


@pytest.mark.usefixtures("triton_kernel")
def test_graph_reads_current_slots_and_rounding_seed():
    args = _inputs(3, 3, pool_dtype=torch.float16)
    seed = torch.tensor([42], device="cuda")
    write = torch.tensor([3, 4, 5], device="cuda")
    args.update(
        rand_seed=seed,
        output_state_indices=write,
        output=torch.empty_like(args["v"][:, :, 0]),
    )
    out, pool = decode(**args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        decode(**args)
    args["initial_state_indices"].copy_(torch.tensor([1, -1, 0], device="cuda"))
    write.add_(3)
    before = pool.clone()
    out.fill_(7)
    decode(**args)
    expected, after = out.clone(), pool.clone()
    pool.copy_(before)
    out.fill_(7)
    graph.replay()
    assert torch.equal(out, expected) and torch.equal(pool, after)
    seed.add_(1)
    graph.replay()
    assert torch.equal(out, expected) and not torch.equal(pool, after)


@pytest.mark.parametrize("t,n", [(1, 1), (3, 3), (4, 3), (16, 4)])
@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize(
    "state_dtype,seed",
    [(torch.float32, None), (torch.float16, None), (torch.float16, 42)],
)
@pytest.mark.usefixtures("triton_kernel")
def test_verify_into_separate_state_checkpoints(
    t, n, normalize, padded, state_dtype, seed
):
    from tests.gdn import test_cake_gdp_decode as ref

    args = _inputs(t, n, pool_dtype=state_dtype)
    args["use_qk_l2norm"] = normalize
    if not padded:
        args["initial_state"] = args["initial_state"].contiguous()
    if seed is not None:
        args["rand_seed"] = torch.tensor([seed], device="cuda")
    slots = torch.arange(6, 6 + 3 * t, device="cuda", dtype=torch.int32).view(3, t)
    if t > 1:
        slots[0, 1] = -1
    args["ssm_state_indices"] = slots
    live = args["initial_state"][:3]
    before = live.clone()
    expected, states = decode(**args)
    snapshots = torch.full_like(states, -1.25, memory_format=torch.contiguous_format)
    out, pool = decode(**dict(args, initial_state=live), state_checkpoints=snapshots)

    assert pool is live and ref._same_bits(live, before)
    assert ref._same_bits(out, expected)
    read = args["initial_state_indices"]
    rows, steps = torch.where((read[:, None] >= 0) & (slots >= 0))
    written = slots[rows, steps].long()
    assert ref._same_bits(snapshots[written], states[written])
    snapshots[written] = -1.25
    assert (snapshots == -1.25).all()

    if state_dtype == torch.float16:
        # Preserve the row padding in the twin. Conversion with .float()
        # alone packs the rows and changes the kernel specialization.
        full = torch.empty_strided(
            states.shape, states.stride(), device=states.device, dtype=torch.float32
        )
        full.copy_(states)
        twin = dict(args, initial_state=full)
        twin.pop("rand_seed", None)
        twin_out, _ = decode(**twin)
        assert ref._same_bits(out, twin_out)
        bits = ref._expected_fp16_bits(
            SimpleNamespace(pool=states, read=read),
            SimpleNamespace(pool=full),
            written.tolist(),
            rows.tolist(),
            seed,
            10,
        )
        assert torch.equal(
            states[written].cpu().view(torch.uint16), torch.from_numpy(bits)
        )


@pytest.mark.usefixtures("triton_kernel")
def test_out_of_range_slots_skip_only_the_affected_row_or_store():
    args = _inputs(2, 3)
    # Keep a guard slot just past each view so an erroneous store is observable.
    backing = args["initial_state"]
    before = backing.clone()
    pool = backing[:-1]
    args["initial_state"] = pool
    args["initial_state_indices"][2] = len(pool)
    write = torch.tensor([len(pool), 4, 5], device="cuda")
    out, _ = decode(**args, output_state_indices=write)
    assert not out[2].count_nonzero() and out[0].count_nonzero()
    assert not torch.equal(pool[4], before[4])
    assert torch.equal(backing[:4], before[:4]) and torch.equal(backing[5:], before[5:])

    backing.copy_(before)
    slots = torch.tensor([[2, 0], [1, -1], [0, 1]], dtype=torch.int32, device="cuda")
    checkpoints = torch.zeros_like(pool[:3].contiguous())
    actual, _ = decode(
        **args, ssm_state_indices=slots, state_checkpoints=checkpoints[:2]
    )
    assert torch.equal(actual, out) and torch.equal(backing, before)
    assert checkpoints[0].count_nonzero()
    assert checkpoints[1].count_nonzero() and not checkpoints[2].count_nonzero()


def test_output_cannot_overwrite_live_pool_in_checkpoint_mode():
    args = _inputs(2, 3, pool_dtype=torch.float16)
    pool = args["initial_state"]
    before = pool.clone()
    output = pool[5, 0, :12, :64].view(3, 2, 2, 64)
    slots = torch.arange(6, device="cuda", dtype=torch.int32).view(3, 2)
    with pytest.raises(ValueError, match="output must be disjoint from initial_state"):
        decode(
            **args,
            output=output,
            ssm_state_indices=slots,
            state_checkpoints=torch.empty_like(pool.contiguous()),
        )
    assert torch.equal(pool, before)


def test_invalid_snapshot_and_rounding_modes():
    args = _inputs(2, 2)
    with pytest.raises(ValueError, match="state_checkpoints requires backend"):
        cake_gated_delta_product_mtp(**args, state_checkpoints=args["initial_state"])
    with pytest.raises(ValueError, match="backend must be"):
        cake_gated_delta_product_mtp(**args, backend="auto")
    slots = torch.arange(6, 12, device="cuda", dtype=torch.int32).view(3, 2)
    with pytest.raises(ValueError, match="ssm_state_indices"):
        decode(**args, state_checkpoints=args["initial_state"].contiguous())
    with pytest.raises(ValueError, match="state_checkpoints"):
        decode(
            **args,
            ssm_state_indices=slots,
            state_checkpoints=args["initial_state"].half(),
        )
    live = args["initial_state"].contiguous()
    with pytest.raises(ValueError, match="disjoint"):
        decode(
            **dict(args, initial_state=live),
            ssm_state_indices=slots,
            state_checkpoints=live[1:],
        )
    # The first checkpoint would overwrite the caller's output indices.
    write = live[6, 0, 0, :3].view(torch.int32)
    write.copy_(args["initial_state_indices"])
    with pytest.raises(ValueError, match="disjoint"):
        decode(
            **args,
            output_state_indices=write,
            ssm_state_indices=slots,
            state_checkpoints=live,
        )
    with pytest.raises(ValueError, match="disable_state_update"):
        decode(**args, ssm_state_indices=slots, disable_state_update=True)
    with pytest.raises(ValueError, match="ssm_state_indices"):
        decode(**args, ssm_state_indices=slots.long())
    with pytest.raises(ValueError, match="rand_seed"):
        decode(**args, rand_seed=torch.tensor([42], device="cuda"))
