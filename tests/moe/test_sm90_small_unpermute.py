# SPDX-License-Identifier: Apache-2.0
"""Check the FlashInfer deterministic MoE unpermute binding."""

import hashlib
import itertools


def cases():
    # (tokens, width, routes, layout, PDL). Two PDL settings for every shape.
    rows = [
        (t, 2048, 8, kind)
        for t, kind in itertools.product(range(1, 9), ("dense", "partial"))
    ]
    rows += [(t, 2048, 8, "dense") for t in (9, 16, 64)]
    rows += [
        (3, h, k, "dense")
        for h, k in (
            (1024, 8),
            (3072, 8),
            (4096, 8),
            (4096, 4),
            (2048, 1),
            (2048, 4),
            (2048, 16),
        )
    ]
    rows += [
        (3, 2048, 8, kind)
        for kind in (
            "permuted",
            "bf16_scales",
            "half",
            "half_scales",
            "offset_ids",
            "offset_scales",
            "aligned_slice",
            "one_valid",
            "empty",
            "cancel",
            "signed_zero",
            "extreme",
            "nonfinite",
            "weight_special",
        )
    ]
    for h in range(3072, 8193, 512):
        rows += [(t, h, 8, "partial") for t in (1, 8, 9)]
        rows.append((2, h, 8, "dense"))
    rows += [
        (3, 4096, 8, kind)
        for kind in (
            "one_valid",
            "empty",
            "signed_zero",
            "extreme",
            "nonfinite",
            "offset_ids",
            "offset_scales",
            "permuted",
            "bf16_scales",
            "half",
        )
    ]
    rows += [(1, h, 8, "dense") for h in (2056, 2560, 8704)]
    # Changing a singleton stride is legal and preserves contiguity.
    rows.append((1, 2048, 8, "singleton_stride"))
    return [(*case, pdl) for case in rows for pdl in (False, True)]


def build_inputs(case, seed):
    import torch

    t, h, k, kind, pdl = case
    device = "cuda"
    gen = torch.Generator(device=device).manual_seed(seed)
    dtype = torch.float16 if kind in ("half", "half_scales") else torch.bfloat16
    n = t * k
    x = torch.randint(-256, 257, (n, h), generator=gen, device=device).to(dtype) / 128
    idx = torch.randperm(n, dtype=torch.int32, device=device, generator=gen)
    w = torch.randint(1024, 1 << 22, (n,), generator=gen, device=device).float() / (
        1 << 24
    )
    if kind in ("bf16_scales", "half_scales"):
        w = w.to(dtype)
    if kind == "offset_ids":
        idx = torch.cat((idx[:1], idx))[1:]
    if kind == "offset_scales":
        w = torch.cat((w[:1], w))[1:]
    idx, w = idx.reshape(t, k), w.reshape(t, k)
    backing = torch.full((t * h + 16,), 77, device=device, dtype=dtype)
    y = backing[8:-8].view(t, h)
    if kind == "aligned_slice":
        x = torch.cat((x[:1, :8].flatten(), x.flatten()))[8:].view(n, h)
    if kind == "singleton_stride":
        y = y.as_strided((1, h), (h + 3, 1))
        w = w.as_strided((1, k), (k + 1, 1))
    if kind == "partial":
        idx[(idx + seed) % 3 == 0] = -1
    if kind == "one_valid":
        idx[:, :-1] = -1
    if kind == "empty":
        idx.fill_(-1)
    if kind == "cancel":
        x[1::2].copy_(-x[::2])
        w[:, 1::2].copy_(w[:, ::2].clone())
    if kind == "signed_zero":
        x.fill_(-0.0)
        x[:, 1::2] = 0.0
        w[:, ::2] *= -1
    if kind == "extreme":
        info = torch.finfo(dtype)
        for j, value in enumerate(
            (
                info.max,
                info.min,
                info.tiny,
                -info.tiny,
                info.tiny / 128,
                -info.tiny / 128,
            )
        ):
            x[:, j::6] = value
        w[:, 0] = 2
    if kind == "nonfinite":
        x[0::k, ::4] = float("nan")
        x[1::k, 1::4] = float("inf")
        x[2::k, 2::4] = -float("inf")
        x[3::k, 2::4] = float("inf")
    if kind == "weight_special":
        x[::k].fill_(1)
        w[:, 0] = torch.tensor(
            [float("nan"), float("inf"), -float("inf")], device=device
        )
    x[idx.flatten() < 0] = float("nan")
    w[idx < 0] = float("nan")
    assert all(a.is_contiguous() for a in (x, y, idx, w))
    assert x.data_ptr() % 16 == y.data_ptr() % 16 == 0
    return (x, y, idx, w, t, k, pdl, kind != "permuted"), backing


def checksum(*tensors):
    import torch

    h = hashlib.sha256()
    for tensor in tensors:
        h.update(
            tensor.flatten().contiguous().view(torch.uint8).cpu().numpy().tobytes()
        )
    return h.hexdigest()


def exercise(case, seed):
    import torch
    from flashinfer.fused_moe.cute_dsl.moe_utils import moe_unpermute

    args, guard = build_inputs(case, seed)
    x, y, indices, weights, t, k, pdl, expanded = args
    stream = torch.cuda.current_stream()

    def check():
        assert all(bool((a == 77).all()) for a in (guard[:8], guard[-8:]))
        if case[3] in ("extreme", "nonfinite", "weight_special"):
            if case[3] == "extreme":
                assert (
                    torch.isposinf(y[:, ::6]).all() and torch.isneginf(y[:, 1::6]).all()
                )
            elif case[3] == "nonfinite":
                assert torch.isnan(y[:, ::4]).all() and torch.isnan(y[:, 2::4]).all()
                assert (
                    torch.isposinf(y[:, 1::4]).all()
                    and torch.isfinite(y[:, 3::4]).all()
                )
            else:
                assert torch.isnan(y[0]).all() and torch.isinf(y[1:]).all()
            return
        # Exact product and sum for the bounded dyadic test inputs.
        z = x if expanded else x[indices.flatten().long().clamp_min(0)]
        acc = torch.zeros_like(y, dtype=torch.float32)
        for j in range(k):
            value = acc.double() + z[j::k].double() * weights[:, j : j + 1].double()
            acc = torch.where(indices[:, j : j + 1] >= 0, value.float(), acc)
        assert torch.equal(acc.to(y.dtype).view(torch.int16), y.view(torch.int16)), case

    before = checksum(x, indices, weights)
    y.fill_(float("nan"))
    moe_unpermute(*args)
    check()
    eager = checksum(y)
    graph = torch.cuda.CUDAGraph()
    stream.synchronize()
    graph.capture_begin()
    moe_unpermute(*args)
    graph.capture_end()
    y.fill_(float("nan"))
    graph.replay()
    check()
    assert checksum(y) == eager and before == checksum(x, indices, weights)
    # Rebind only data, never pointers. All-negative routes must store +0.
    indices.fill_(-1)
    weights.fill_(float("nan"))
    x.fill_(float("nan"))
    y.fill_(float("nan"))
    graph.replay()
    assert not bool(y.view(torch.int16).any())
    # Change route values and the active slot after capture.
    indices[:, -1] = torch.arange(t, device="cuda", dtype=torch.int32)
    weights[:, -1] = 0.5
    if expanded:
        x[k - 1 :: k].fill_(3)
    else:
        x[:t].fill_(3)
    graph.replay()
    assert bool((y == 1.5).all())
    assert all(bool((a == 77).all()) for a in (guard[:8], guard[-8:]))
    return before, eager, checksum(y)


def test_small_deterministic_unpermute():
    import pytest
    import torch

    from flashinfer.utils import device_support_pdl

    if not torch.cuda.is_available() or not device_support_pdl(
        torch.device("cuda", torch.cuda.current_device())
    ):
        pytest.skip("Requires SM90 or newer for PDL")
    with torch.cuda.stream(torch.cuda.Stream()):
        previous = None
        for i, case in enumerate(cases()):
            hashes = exercise(case, 31341 + i // 2)
            if i % 2:
                assert hashes == previous, case
            else:
                previous = hashes


def test_unpermute_cold_thread_capture():
    """Capture on a fresh thread, then call eagerly on a different stream."""
    from concurrent.futures import ThreadPoolExecutor

    import pytest
    import torch

    from flashinfer.fused_moe.cute_dsl.moe_utils import moe_unpermute

    from flashinfer.utils import get_compute_capability

    if not torch.cuda.is_available() or get_compute_capability(
        torch.device("cuda", torch.cuda.current_device())
    ) != (9, 0):
        pytest.skip("Requires SM90")
    device = torch.cuda.current_device()
    with torch.cuda.stream(torch.cuda.Stream()):
        warm, _ = build_inputs((9, 2048, 8, "dense", True), 710)
        moe_unpermute(*warm)
        torch.cuda.current_stream().synchronize()

    def capture():
        with torch.cuda.device(device), torch.cuda.stream(torch.cuda.Stream()):
            args, _ = build_inputs((3, 2048, 8, "dense", True), 719)
            graph = torch.cuda.CUDAGraph()
            torch.cuda.current_stream().synchronize()
            graph.capture_begin()
            moe_unpermute(*args)
            graph.capture_end()
            graph.replay()
            expected = checksum(args[1])
            torch.cuda.current_stream().synchronize()
            with torch.cuda.stream(torch.cuda.Stream()):
                args[1].fill_(float("nan"))
                moe_unpermute(*args)
                assert checksum(args[1]) == expected

    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(capture).result()


def test_sm90_deterministic_finalize_boundary():
    """Exercise the full MoE on both sides of the row cutoff."""
    import pytest
    import torch

    from flashinfer.cute_dsl.utils import is_cute_dsl_available
    from flashinfer.utils import get_compute_capability

    if not torch.cuda.is_available() or not is_cute_dsl_available():
        pytest.skip("Requires CUDA and CuTe DSL")
    device = torch.device("cuda", torch.cuda.current_device())
    if get_compute_capability(device) != (9, 0):
        pytest.skip("Requires SM90")
    from flashinfer.fused_moe.cute_dsl.sm90_fused_moe import cute_dsl_fused_moe_bf16

    with torch.cuda.stream(torch.cuda.Stream()):
        gen = torch.Generator(device=device).manual_seed(182)

        def rand(*shape):
            return (
                torch.randn(*shape, device=device, generator=gen, dtype=torch.bfloat16)
                * 0.125
            )

        w1, w2 = rand(128, 1536, 2048), rand(128, 2048, 768)
        for rows in (8, 9):
            x = rand(rows, 2048)
            ids = torch.arange(rows * 8, device=device, dtype=torch.int32).view(rows, 8)
            scales = torch.full((rows, 8), 0.125, device=device, dtype=torch.float32)

            def run(pdl):
                return cute_dsl_fused_moe_bf16(
                    x,
                    ids,
                    scales,
                    w1,
                    w2,
                    num_experts=128,
                    top_k=8,
                    use_fused_finalize=False,
                    enable_pdl=pdl,
                    tactic=(128, ((128, 128), 1), ((128, 128), (1, 1), False)),
                )

            ref = run(False).clone()
            assert torch.equal(run(True), ref)
            graph = torch.cuda.CUDAGraph()
            torch.cuda.current_stream().synchronize()
            graph.capture_begin()
            out = run(True)
            graph.capture_end()
            graph.replay()
            assert torch.equal(out, ref)
            ids.add_(11)
            scales[:, 0] = 0.5
            graph.replay()
            assert not torch.equal(out, ref)
            assert torch.equal(out, run(False))
