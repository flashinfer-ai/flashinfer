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

Tests of ``flashinfer.sampling.softcap_sampling_from_logits``.

The reference is a direct FP32 PyTorch evaluation of the contract (exact tanh, softmax and
log-softmax) with the Gumbel noise from the contract's Philox stream in int64 tensor
arithmetic. The kernels use approximate tanh / ex2 / lg2, so:

* argmax / sample may differ only on a few rows, each a near-tie: in FP64, the kernel's
  column scores within softcap * 2^-10 (the approximate tanh's error) of the reference's
  argmax column, and within softcap * 2^-10 / t + 1e-3 of its sample column;
* entropy must be within 5e-4 + 1e-4 * |ref| on every row;
* every probability must be within two BF16 ulps (representable values, with subnormals
  flushed to zero) of the reference's BF16-rounded value, each row's L1 distance within 1e-2,
  and the mean row L1 distance and the |mean signed row-sum difference| within 1e-4 and 5e-5
  (normalization bias).

These bounds were calibrated against independent FP64 / libdevice re-implementations and
reject a wrong Philox lane, a wrong counter, unnormalized or biased probabilities and
temperature mix-ups. The seed, graph and repeated-launch tests require bit-identical
results: the kernels' reductions are fixed-order.
"""

import pytest
import torch

import flashinfer

V = 262144
f = flashinfer.sampling.softcap_sampling_from_logits


def _supported() -> bool:
    if not torch.cuda.is_available():
        return False
    from flashinfer.cute_dsl.availability import is_cute_dsl_available

    major, minor = torch.cuda.get_device_capability()
    return f.is_compute_capability_supported(major * 10 + minor) and (
        is_cute_dsl_available()
    )


requires_kernels = pytest.mark.skipif(
    not _supported(), reason="needs SM90 / SM100 / SM103 and nvidia-cutlass-dsl"
)


# --- FP32 PyTorch reference -------------------------------------------------------------------
def _mul_hi_lo(a, x):
    """High and low 32-bit words of ``a * x`` (32-bit constant, int64 ``x`` in [0, 2**32)),
    split at 16 bits so no int64 intermediate overflows."""
    low = a * (x & 0xFFFF)
    mid = a * (x >> 16) + (low >> 16)
    return mid >> 16, ((mid & 0xFFFF) << 16) | (low & 0xFFFF)


def philox_uniforms(key, start, n):
    """Uniforms ``u[start : start + n]`` of the contract's stream: element ``i`` is word
    ``i & 3`` of Philox4x32-10 with key ``(key, 0)`` at counter ``(i >> 2, 0, 0, 0)`` (low word
    first), mapped to [0, 1) as Triton's ``tl.uint_to_uniform_float`` does."""
    mask = 0xFFFFFFFF
    q0, q1 = start >> 2, (start + n + 3) >> 2
    q = torch.arange(q0, q1, dtype=torch.int64, device="cuda")
    c0, c1, c2, c3 = q & mask, q >> 32, torch.zeros_like(q), torch.zeros_like(q)
    k0, k1 = key, 0
    for _ in range(10):
        hi_b, lo_b = _mul_hi_lo(0xCD9E8D57, c2)
        hi_a, lo_a = _mul_hi_lo(0xD2511F53, c0)
        c0, c1, c2, c3 = hi_b ^ c1 ^ k0, lo_b, hi_a ^ c3 ^ k1, lo_a
        k0 = (k0 + 0x9E3779B9) & mask
        k1 = (k1 + 0xBB67AE85) & mask
    words = torch.stack((c0, c1, c2, c3), dim=-1).view(-1)
    words = words[start - 4 * q0 : start - 4 * q0 + n]
    signed = words - ((words >> 31) << 32)  # the word as an int32
    folded = torch.where(signed < 0, -signed - 1, signed)
    return folded.to(torch.float32) * 4.6566127342e-10


@torch.no_grad()
def reference(logits, temperature, seed, softcap):
    """FP32 evaluation of the contract, 32 rows at a time."""
    R, vocab = logits.shape
    temps = temperature.repeat_interleave(R // temperature.numel())
    argmax = torch.empty(R, dtype=torch.int64, device="cuda")
    sample = torch.empty_like(argmax)
    entropy = torch.empty(R, dtype=torch.float32, device="cuda")
    probs = torch.empty(R, vocab, dtype=torch.bfloat16, device="cuda")
    for r0 in range(0, R, 32):
        r1 = min(R, r0 + 32)
        t = temps[r0:r1, None]
        x = torch.tanh(logits[r0:r1].float() / softcap) * softcap
        argmax[r0:r1] = x.argmax(dim=-1)
        scaled = x * (1.0 / t.clamp_min(1e-10))
        logp = torch.log_softmax(scaled, dim=-1)
        p = logp.exp()
        entropy[r0:r1] = -(p * logp).sum(dim=-1)
        probs[r0:r1] = p.to(torch.bfloat16)
        u = philox_uniforms(seed, r0 * vocab, (r1 - r0) * vocab).view(r1 - r0, vocab)
        g = -torch.log(-torch.log(u.clamp_min(1e-20)))
        sample[r0:r1] = torch.where(t > 0, scaled + g, scaled).argmax(dim=-1)
    return argmax, sample, entropy, probs


# --- inputs and bounds ------------------------------------------------------------------------
def make_inputs(R, n_temps, case, gen_seed=0):
    g = torch.Generator(device="cuda")
    g.manual_seed(gen_seed)
    sigma = 1.5 + 2.5 * torch.rand((R, 1), generator=g, device="cuda")
    logits = torch.empty(R, V, dtype=torch.bfloat16, device="cuda")
    for r0 in range(0, R, 256):
        r1 = min(R, r0 + 256)
        logits[r0:r1] = (
            torch.randn((r1 - r0, V), generator=g, device="cuda") * sigma[r0:r1]
        ).to(torch.bfloat16)
    # confident positions: up to three distinct tokens per row lifted by U(4, 28)
    seg = V // 3
    cols = (
        torch.randint(0, seg, (R, 3), generator=g, device="cuda")
        + torch.arange(3, device="cuda") * seg
    )
    lift = 4.0 + 24.0 * torch.rand((R, 3), generator=g, device="cuda")
    on = torch.rand((R, 3), generator=g, device="cuda") < torch.tensor(
        [0.85, 0.4, 0.2], device="cuda"
    )
    vals = logits.gather(1, cols).float() + torch.where(
        on, lift, torch.zeros_like(lift)
    )
    logits.scatter_(1, cols, vals.to(torch.bfloat16))
    temperature = 0.4 + 0.4 * torch.rand((n_temps,), generator=g, device="cuda")
    if case == "edge":
        rows = torch.arange(R, device="cuda")
        wide = rows % 5 == 2
        logits[wide] = (logits[wide].float() * 3.0).clamp(-60, 60).to(torch.bfloat16)
        peaked = rows % 11 == 5
        pk_col = torch.randint(0, V, (R,), generator=g, device="cuda")
        logits[peaked, pk_col[peaked]] = 45.0
        tie = rows % 7 == 3
        t_lo = torch.randint(0, V // 2, (R,), generator=g, device="cuda")
        t_hi = t_lo + 1 + torch.randint(0, V // 2 - 1, (R,), generator=g, device="cuda")
        top = (logits.amax(dim=1).float() + 1.0).to(torch.bfloat16)
        logits[tie, t_hi[tie]] = top[tie]
        logits[tie, t_lo[tie]] = top[tie]
        per = R // n_temps
        if per > 1:
            logits[R - max(1, per // 4) :] = 0  # padded rows of the last group
        special = torch.tensor([0.0, 0.05, 1.5, 0.4], device="cuda")
        k = min(n_temps, special.numel())
        temperature[:k] = special[:k]
    return logits, temperature


def check(out, logits, temperature, seed, softcap):
    """The calibrated bounds of the module docstring, against ``reference``."""
    r_am, r_sm, r_en, r_pr = reference(logits, temperature, seed, softcap)
    am, sm, en, pr = out
    R, vocab = r_pr.shape
    temps = temperature.repeat_interleave(R // temperature.numel())
    for name, a, b, frac in (("argmax", r_am, am, 5e-4), ("sample", r_sm, sm, 2e-3)):
        assert bool(((b >= 0) & (b < vocab)).all()), f"{name} index out of range"
        rows = (a != b).nonzero()[:, 0].tolist()
        assert len(rows) <= max(1, int(frac * R)), (
            f"{name}: {len(rows)} of {R} rows differ"
        )
        # each mismatch must be a near-tie of the FP64 score it maximizes
        for r in rows:
            cols = torch.stack((a[r], b[r]))
            sc = torch.tanh(logits[r, cols].double() / softcap) * softcap
            tol = softcap * 2.0**-10
            if name == "sample":
                t = float(temps[r])
                sc, tol = sc / max(t, 1e-10), tol / max(t, 1e-10) + 1e-3
                if t > 0:
                    u = [philox_uniforms(seed, r * vocab + c, 1) for c in cols.tolist()]
                    sc = sc - torch.log(
                        -torch.log(torch.cat(u).double().clamp_min(1e-20))
                    )
            best, got = sc.tolist()
            assert best - got <= tol, (
                f"{name}: row {r} picked {int(b[r])} with score {got}, "
                f"reference {int(a[r])} with {best} (tolerance {tol})"
            )
    assert torch.isfinite(en).all()
    err = (en.double() - r_en.double()).abs()
    assert bool((err <= 5e-4 + 1e-4 * r_en.double().abs()).all()), (
        f"entropy max error {float(err.max())}"
    )
    sum_l1 = sum_bias = 0.0
    for r0 in range(0, R, 128):
        a = r_pr[r0 : r0 + 128]
        b = pr[r0 : r0 + 128]
        assert torch.isfinite(b).all()
        # Non-negative BF16 values order like their bit patterns, so a bit-pattern distance
        # counts representable values (ulps). The kernels flush subnormals to zero
        # (ex2.approx.ftz): every subnormal counts as zero, and 2^-126 as one ulp above it.
        ulps = (
            (b.view(torch.int16).int() - 0x7F).clamp_min(0)
            - (a.view(torch.int16).int() - 0x7F).clamp_min(0)
        ).abs()
        assert int(ulps.max()) <= 2, f"probability {int(ulps.max())} BF16 ulps away"
        diff = b.float() - a.float()
        l1 = diff.abs().sum(dim=1, dtype=torch.float64)
        assert float(l1.max()) <= 1e-2, f"row L1 {float(l1.max())}"
        sum_l1 += float(l1.sum())
        sum_bias += float(diff.sum(dtype=torch.float64))
    assert sum_l1 / R <= 1e-4, f"mean row L1 {sum_l1 / R}"
    assert abs(sum_bias) / R <= 5e-5, f"mean row-sum bias {abs(sum_bias) / R}"


def assert_equal(a, b):
    for x, y in zip(a, b, strict=True):
        assert torch.equal(x, y)


def empty_outputs(rows):
    return (
        torch.empty(rows, dtype=torch.int64, device="cuda"),
        torch.empty(rows, dtype=torch.int64, device="cuda"),
        torch.empty(rows, dtype=torch.float32, device="cuda"),
        torch.empty(rows, V, dtype=torch.bfloat16, device="cuda"),
    )


# --- tests ------------------------------------------------------------------------------------
@requires_kernels
@pytest.mark.parametrize(
    "rows,n_temps", [(1, 1), (24, 24), (256, 1), (300, 3), (1024, 32), (1536, 6)]
)
@pytest.mark.parametrize("case", ["serving", "edge"])
def test_matches_reference(rows, n_temps, case):
    logits, temperature = make_inputs(rows, n_temps, case)
    seed = 1234567
    check(f(logits, temperature, seed, 30.0), logits, temperature, seed, 30.0)


@requires_kernels
@pytest.mark.parametrize("softcap", [2.0**-16, 1.0, 64.0])
def test_softcap_range(softcap):
    logits, temperature = make_inputs(64, 1, "serving", gen_seed=1)
    # Keep logits / softcap distributed as at softcap 30: a softcap far below the logits
    # saturates tanh, and the argmax among saturated columns is a rounding tie.
    logits = (logits.float() * (softcap / 30.0)).to(torch.bfloat16)
    temperature = temperature * (softcap / 30.0)
    check(f(logits, temperature, 99, softcap), logits, temperature, 99, softcap)


@requires_kernels
def test_seed_tensor_and_determinism():
    logits, temperature = make_inputs(512, 2, "serving", gen_seed=2)
    key = 2**32 - 7
    a = f(logits, temperature, key, 30.0)
    check(a, logits, temperature, key, 30.0)
    for seed in (
        torch.tensor([key], dtype=torch.int64, device="cuda"),
        torch.tensor([(3 << 32) | key, 1], dtype=torch.int64, device="cuda"),
        key,
    ):  # only element 0's low 32 bits matter
        assert_equal(a, f(logits, temperature, seed, 30.0))
    d = f(logits, temperature, 5, 30.0)
    assert torch.equal(a[0], d[0]) and torch.equal(a[3], d[3])
    assert not torch.equal(a[1], d[1])  # only the sample depends on the seed


@requires_kernels
def test_repeated_launches_mixed_rows():
    """Each launch must leave the exchange workspace clean for the next, whatever its size."""
    sizes = [(24, 24), (256, 1), (8, 8), (1536, 6), (1, 1), (300, 3)]
    inputs = [make_inputs(r, n, "serving", gen_seed=r) for r, n in sizes]
    base = [f(L, T, 11, 30.0) for L, T in inputs]
    for _ in range(20):
        for (L, T), b in zip(inputs, base, strict=True):
            assert_equal(f(L, T, 11, 30.0), b)


@requires_kernels
def test_cuda_graph_replay():
    rows = 1536
    logits, temperature = make_inputs(rows, 6, "serving", gen_seed=4)
    seed = torch.tensor([3], dtype=torch.int64, device="cuda")
    out = empty_outputs(rows)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        f(logits, temperature, seed, 30.0, out=out)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        f(logits, temperature, seed, 30.0, out=out)
    for value in (17, 2**31 + 5, 17):
        seed.fill_(value)
        g.replay()
        eager = f(logits, temperature, value, 30.0)
        torch.cuda.synchronize()
        assert_equal(out, eager)


@requires_kernels
def test_cuda_graphs_on_one_stream(monkeypatch):
    """Graphs captured on one stream replay in any order, around eager calls on that stream:
    each captured call owns a workspace that its graph zeroes, apart from the eager one."""
    from flashinfer.cute_dsl.softcap_sampling import launch

    workspaces = []

    def spy(device):
        ws = real(device)
        workspaces.append((torch.cuda.is_current_stream_capturing(), ws.data_ptr()))
        return ws

    real = launch._workspace
    monkeypatch.setattr(launch, "_workspace", spy)
    inputs = [
        make_inputs(r, n, "serving", gen_seed=r) for r, n in ((1536, 6), (300, 3))
    ]
    outs = [empty_outputs(L.shape[0]) for L, _ in inputs]
    seed = torch.tensor([3], dtype=torch.int64, device="cuda")
    for (L, T), out in zip(inputs, outs, strict=True):
        # compile the tensor-seed kernels, on another stream
        f(L, T, seed, 30.0, out=out)
    graphs = [torch.cuda.CUDAGraph() for _ in inputs]
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):  # s's first call is captured
        for g, (L, T), out in zip(graphs, inputs, outs, strict=True):
            with torch.cuda.graph(g, stream=s):
                f(L, T, seed, 30.0, out=out)
        for value in (17, 2**31 + 5):
            seed.fill_(value)
            # eager calls on s before the replays (first value) and between them (second)
            eager = [f(L, T, value, 30.0) for L, T in inputs]
            for i in (1, 0):  # the second graph first
                graphs[i].replay()
                assert_equal(outs[i], eager[i])
    torch.cuda.current_stream().wait_stream(s)
    captured = [p for capturing, p in workspaces if capturing]
    assert len(captured) == 2 and captured[0] != captured[1]
    assert not set(captured) & {p for capturing, p in workspaces if not capturing}


@requires_kernels
def test_unsupported_inputs_raise():
    """Inputs outside what the kernels serve raise: there is no fallback."""
    logits, temperature = make_inputs(8, 2, "serving", gen_seed=5)
    buf = torch.empty(8 * V + 8, dtype=torch.bfloat16, device="cuda")
    unaligned = buf[1 : 1 + 8 * V].view(8, V)
    unaligned.copy_(logits)
    strided = torch.empty(V, 8, dtype=torch.bfloat16, device="cuda").t()
    strided.copy_(logits)
    for args, match in (
        ((logits[:, :1000].contiguous(), temperature, 9, 30.0), "262144 columns"),
        ((unaligned, temperature, 9, 30.0), "aligned"),
        ((strided, temperature, 9, 30.0), "contiguous"),
        ((logits, temperature, 9, 65.0), "softcap"),
        ((logits, temperature, 9, 2.0**-17), "softcap"),
    ):
        with pytest.raises(ValueError, match=match):
            f(*args)
