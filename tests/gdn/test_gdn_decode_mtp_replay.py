"""
Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import math

import pytest
import torch


def _inputs(m, batch=2):
    rng = torch.Generator().manual_seed(5090)

    def rand(*shape):
        return torch.randn(batch, *shape, generator=rng, dtype=torch.float64)

    q, k = (torch.nn.functional.normalize(rand(m, 2, 128)) for _ in range(2))
    g = rand(m, 4).sigmoid()
    g[:, :, 0] = 1
    g[:, m // 2, 1] = 0
    return q, k, rand(m, 4, 128), rand(4, 128, 128), g, rand(m, 4).sigmoid()


def _sequential(q, k, v, state, g, beta):
    states, outputs, log = [state], [], []
    for i in range(q.size(1)):
        key, query = (x[:, i].repeat_interleave(2, 1) for x in (k, q))
        decay = state * g[:, i, :, None, None]
        z = beta[:, i, :, None] * (v[:, i] - (decay @ key[..., None]).squeeze(-1))
        state = torch.addcmul(decay, z[..., None], key[..., None, :])
        states.append(state)
        outputs.append((state @ query[..., None]).squeeze(-1) / math.sqrt(128))
        log.append(torch.cat((g[:, i, :, None], key, z), -1))
    return torch.stack(outputs, 1), states, torch.stack(log, 1)


@pytest.mark.parametrize("m", [1, 2, 3, 4, 8])
def test_causal_wy_and_prefixes(m):
    args = _inputs(m)
    out, states, log = _sequential(*args)
    q, k, v, s, g, beta = args
    q, k = (x.transpose(1, 2).repeat_interleave(2, 1) for x in (q, k))
    g, beta, v = (x.transpose(1, 2) for x in (g, beta, v))
    p = g.cumprod(-1).unsqueeze(-1)
    # Build interval products without dividing by a possibly zero cumulative gate.
    d = g.new_zeros((*g.shape, m))
    for i in range(m):
        d[..., i, i] = 1
        if i:
            d[..., i, :i] = d[..., i - 1, :i] * g[..., i, None]
    lhs = (beta[..., None] * d * (k @ k.mT)).tril(-1) + torch.eye(m)
    rhs = beta[..., None] * (v - p * (k @ s.mT))
    z = torch.linalg.solve_triangular(lhs, rhs, upper=False, unitriangular=True)
    wy = (p * (q @ s.mT) + (d * (q @ k.mT)) @ z) / math.sqrt(128)
    torch.testing.assert_close(wy, out.transpose(1, 2), atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(
        z, log[..., 129:].transpose(1, 2), atol=1e-12, rtol=1e-12
    )
    for r, expected in enumerate(states):
        replay = s
        for step in log[:, :r].unbind(1):
            gate, key, innovation = step.split([1, 128, 128], -1)
            replay = torch.addcmul(
                replay * gate[..., None], innovation[..., None], key[..., None, :]
            )
        assert torch.equal(replay, expected)
        if r:
            correction = (z * d[..., r - 1, :, None]).mT @ k
            torch.testing.assert_close(
                p[..., r - 1, :, None] * s + correction,
                expected,
                atol=1e-12,
                rtol=1e-12,
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("m", [1, 2, 3, 4, 8])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cuda_prefixes(m, dtype):
    from flashinfer.gdn_kernels import gdn_decode_mtp_replay as mtp

    args = [x.float().cuda() for x in _inputs(m)]
    args[:3] = [x.to(dtype) for x in args[:3]]
    q, k, v, s, g, beta = args
    out, log = mtp.gdn_mtp_verify_log(*args)
    ref, states, _ = _sequential(*(x.cpu().double() for x in args))
    assert out.dtype == dtype and log.dtype == torch.float32
    bits = torch.int16 if dtype == torch.bfloat16 else torch.int32
    torch.testing.assert_close(
        out.cpu().double(),
        ref,
        atol=2e-5,
        rtol=0.005 if dtype == torch.bfloat16 else 5e-4,
    )
    state = s.clone()
    for r in range(m + 1):
        if r:
            qi, ki, vi, gi, bi = (
                x[:, r - 1 : r].contiguous() for x in (q, k, v, g, beta)
            )
            single, step = mtp.gdn_mtp_verify_log(qi, ki, vi, state, gi, bi)
            assert torch.equal(single.view(bits), out[:, r - 1 : r].view(bits))
            state = mtp.gdn_mtp_commit_prefix_replay(state, step, 1)
        actual = mtp.gdn_mtp_commit_prefix_replay(s, log, r)
        assert torch.equal(actual.view(torch.int32), state.view(torch.int32))
        torch.testing.assert_close(
            actual.cpu().double(), states[r], atol=2e-5, rtol=5e-4
        )

    grid = (16, 4, 2)
    verify = mtp._verify[grid](s, q, k, v, g, beta, out, log, m, 4, 2, **mtp._OPTIONS)
    replay = mtp._replay[grid](s, log, actual, m, 4, m, **mtp._OPTIONS)
    for kernel in (verify, replay):
        assert ".f64" not in kernel.asm["ptx"]


@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_cpu_bf16_mixed_prefixes(index_dtype):
    q, k, v, s, g, beta = _inputs(4, batch=4)
    q, k, v = (x.bfloat16() for x in (q, k, v))
    s, g, beta = (x.float() for x in (s, g, beta))
    out, states, log = _sequential(q.float(), k.float(), v.float(), s, g, beta)
    assert log.dtype == torch.float32 and out.bfloat16().isfinite().all()
    lengths = torch.tensor([0, 1, 2, 4], dtype=index_dtype)
    replay = s
    for i, step in enumerate(log.unbind(1)):
        gate, key, z = step.split([1, 128, 128], -1)
        updated = torch.addcmul(
            replay * gate[..., None], z[..., None], key[..., None, :]
        )
        replay = torch.where((lengths > i)[:, None, None, None], updated, replay)
    assert torch.equal(replay, torch.stack(states)[lengths, torch.arange(4)])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cuda_mixed_prefixes(dtype, index_dtype):
    from flashinfer.gdn_kernels import gdn_decode_mtp_replay as mtp

    args = [
        x.to(device="cuda", dtype=dtype if i < 3 else torch.float32)
        for i, x in enumerate(_inputs(4, batch=4))
    ]
    s = args[3]
    out, log = mtp.gdn_mtp_verify_log(*args)
    fp_out, fp_log = mtp.gdn_mtp_verify_log(*(x.float() for x in args))
    assert torch.equal(out, fp_out.to(dtype))
    assert torch.equal(log.view(torch.int32), fp_log.view(torch.int32))
    values = [0, 1, 2, 4]
    lengths = torch.tensor(values, device="cuda", dtype=index_dtype)
    expected = torch.stack(
        [mtp.gdn_mtp_commit_prefix_replay(s, log, r)[i] for i, r in enumerate(values)]
    )
    actual = mtp.gdn_mtp_commit_prefix_replay(s, log, lengths)
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
    kernel = mtp._replay[(16, 4, 4)](
        s, log, actual, 4, 4, None, lengths, **mtp._OPTIONS
    )
    assert ".f64" not in kernel.asm["ptx"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_cuda_prefix_validation(index_dtype):
    from flashinfer.gdn_kernels import gdn_decode_mtp_replay as mtp

    valid = torch.empty((), device="cuda", dtype=torch.bool)
    for values in ([0], [0, 3, 8], [1, -1, 3], [0, 8, 9], [0, 2**31 - 1]):
        lengths = torch.tensor(values, device="cuda", dtype=index_dtype)
        mtp._valid_prefixes[(1,)](lengths, valid, len(values), 8, 4, num_warps=1)
        assert valid.item() == all(0 <= x <= 8 for x in values)
    if index_dtype == torch.int64:
        lengths = torch.tensor([2**32 + 1], device="cuda", dtype=index_dtype)
        mtp._valid_prefixes[(1,)](lengths, valid, 1, 8, 1, num_warps=1)
        assert not valid.item()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("b,m", [(1, 8), (4, 3), (16, 8)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_cuda_replay_graph(b, m, dtype):
    from flashinfer.gdn_kernels import gdn_decode_mtp_replay as mtp

    gen = torch.Generator(device="cuda").manual_seed(11258)

    def rand(*shape):
        return torch.randn(b, *shape, device="cuda", generator=gen)

    q, k = [
        torch.nn.functional.normalize(rand(m, 16, 128), dim=-1).to(dtype)
        for _ in range(2)
    ]
    v, s = rand(m, 32, 128).to(dtype), rand(32, 128, 128)
    g, beta = rand(m, 32).sigmoid(), rand(m, 32).sigmoid()
    lengths = torch.zeros(b, 2, device="cuda", dtype=torch.int64)[:, 0]
    saved = s.clone()

    def run():
        out, log = mtp.gdn_mtp_verify_log(q, k, v, s, g, beta)
        return out, log, mtp.gdn_mtp_commit_prefix_replay(s, log, lengths)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out, log, state = run()
    for offset in (0, m, 1):
        lengths.copy_((torch.arange(b, device="cuda") + offset) % (m + 1))
        v.neg_()
        graph.replay()
        ref_out = torch.empty_like(out)
        ref_log = torch.empty_like(log)
        ref_state = torch.empty_like(state)
        grid = (16, 32, b)
        mtp._verify[grid](
            s, q, k, v, g, beta, ref_out, ref_log, m, 32, 2, **mtp._OPTIONS
        )
        mtp._replay[grid](
            s, ref_log, ref_state, m, 32, None, lengths.contiguous(), **mtp._OPTIONS
        )
        for actual, expected in (
            (s, saved),
            (out, ref_out),
            (log, ref_log),
            (state, ref_state),
        ):
            assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
