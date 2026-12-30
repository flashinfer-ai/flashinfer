# SPDX-License-Identifier: Apache-2.0
import subprocess
import sys
from unittest.mock import patch

import pytest
import torch

pytest.importorskip("cutlass.cute")

from flashinfer import gdn_prefill as fi
from flashinfer.experimental import gdn_factorized_triton as backend
from flashinfer.utils import get_compute_capability

NAME = "factorized_triton"


def test_lazy_import():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, flashinfer.gdn_prefill; assert 'flashinfer.experimental.gdn_factorized_triton.kernel' not in sys.modules",
        ],
        check=True,
    )


@pytest.fixture
def sm():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    cc = get_compute_capability(torch.device("cuda"))
    if cc not in ((8, 9), (12, 0)):
        pytest.skip("requires SM89 or SM120")
    pytest.importorskip("triton")
    return cc


def inputs(n, h, sparse=False):
    torch.manual_seed(10981 + n + h)

    def rand(*dims):
        return torch.randn(*dims, device="cuda")

    def ids(data):
        return torch.tensor(data, device="cuda", dtype=torch.int32)

    q, k = [
        torch.nn.functional.normalize(rand(n, h, 128), dim=-1).bfloat16()
        for _ in range(2)
    ]
    v = rand(n, 2 * h, 128).bfloat16()
    pool = (rand(4, 2 * h + 1, 128, 128) * 0.03).bfloat16()[:, : 2 * h]
    pool[2].fill_(float("nan"))
    kw = dict(
        q=q,
        k=k,
        v=v,
        g=(-0.03 * rand(n, 2 * h).abs()).exp(),
        beta=rand(n, 2 * h).sigmoid(),
        use_cp=False,
        cu_seqlens=ids([0, n]),
        initial_state=pool,
        output_state=pool,
        state_indices=ids([1]),
        output_state_indices=ids([2]).long(),
        output_final_state=True,
        output=torch.empty_like(v),
    )
    if sparse:
        slots = [-1] * (n // 512 + 1)
        slots[1], slots[-1] = 2, 0
        cp = torch.full_like(pool, 7.0)
        cp[0].fill_(float("nan"))
        cp[2].fill_(float("nan"))
        kw.update(
            checkpoint_every_n_tokens=512,
            checkpoint_cu_starts=ids([1]).long(),
            checkpoint_state_indices=ids(slots),
            state_checkpoints=cp,
        )
    return kw


def close(x, y):
    x, y = x.float().flatten(), y.float().flatten()
    diff = x - y
    assert diff.abs().max() <= 0.125
    assert diff.norm() <= 0.04 * y.norm()
    assert torch.nn.functional.cosine_similarity(x, y, dim=0) >= 0.999


def run(kw, expected):
    hits = []
    real = backend.try_prefill

    def spy(*args, **kwargs):
        hit = real(*args, **kwargs)
        hits.append(hit)
        return hit

    with patch.object(backend, "try_prefill", spy):
        result = fi.chunk_gated_delta_rule(**kw, backend=NAME)
    assert hits == [expected]
    return result


@pytest.mark.parametrize(
    "n,h,sparse",
    [
        (2048, 8, False),
        (2113, 16, False),
        (4096, 8, True),
        (4096, 16, True),
        (4096, 16, False),
        (16384, 16, False),
    ],
)
def test_native_parity(sm, n, h, sparse):
    kw = inputs(n, h, sparse)
    pool = kw["initial_state"]
    original = pool.clone()
    ref_out, ref_state = fi.chunk_gated_delta_rule(**kw, backend="flashinfer")
    y, s = ref_out.clone(), ref_state[2].clone()
    if sparse:
        cp = kw["state_checkpoints"]
        snapshots = cp.clone()
        cp.fill_(7.0)
        cp[0].fill_(float("nan"))
        cp[2].fill_(float("nan"))
    pool.copy_(original)
    kw["output"].fill_(float("nan"))
    out, final = run(kw, not sparse or sm == (12, 0))
    assert (
        out.data_ptr() == kw["output"].data_ptr()
        and final.data_ptr() == pool.data_ptr()
    )
    close(out, y)
    close(final[2], s)
    assert torch.equal(pool[[0, 1, 3]], original[[0, 1, 3]])
    if sparse:
        for slot in (0, 2):
            close(cp[slot], snapshots[slot])
        assert (cp[[1, 3]] == 7.0).all()


def test_fp32_recurrence(sm):
    kw = inputs(2048, 8)
    kw["state_indices"].fill_(-1)
    out, final = run(kw, True)
    state = torch.zeros_like(final[0], dtype=torch.float32)
    ys = []
    for i in range(2048):
        q, k = [kw[name][i].float().repeat_interleave(2, dim=0) for name in ("q", "k")]
        state *= kw["g"][i, :, None, None]
        delta = (kw["v"][i].float() - (state * k[:, None, :]).sum(-1)) * kw["beta"][
            i, :, None
        ]
        state += delta[:, :, None] * k[:, None, :]
        ys.append((state * q[:, None, :]).sum(-1) * 128**-0.5)
    close(out, torch.stack(ys))
    close(final[2], state)


def test_nan_gate_propagation(sm):
    kw = inputs(2048, 8)
    kw["g"][300, 4] = float("nan")
    ref_out, _ = fi.chunk_gated_delta_rule(
        **(
            kw
            | {
                "output": torch.empty_like(kw["v"]),
                "output_state": kw["initial_state"].clone(),
            }
        ),
        backend="flashinfer",
    )
    out, final = run(kw, True)
    # NaN in g at token 300 (chunk 9, starting at token 288) must propagate to
    # the head's final state and all outputs from that chunk onward without
    # corrupting earlier chunks or other heads.
    assert torch.isfinite(out[:288, 4]).all()
    close(out[:288, 4], ref_out[:288, 4])
    assert torch.isnan(final[2, 4]).all()
    assert torch.isnan(out[288:, 4]).all()
    other_heads = [i for i in range(16) if i != 4]
    assert torch.isfinite(out[:, other_heads]).all()
    assert torch.isfinite(final[2, other_heads]).all()


def test_default_and_fallback(sm, monkeypatch):
    kw = inputs(2048, 8)
    monkeypatch.setenv("FLASHINFER_ALLOW_EXPERIMENTAL_AUTO_BACKENDS", "1")
    with patch.object(
        backend, "try_prefill", side_effect=AssertionError("implicit opt-in")
    ):
        fi.chunk_gated_delta_rule(**kw)
    kw["scale"] = 0.5
    y = fi.chunk_gated_delta_rule(**kw, backend="flashinfer")[0].clone()
    assert torch.equal(run(kw, False)[0], y)
    with pytest.raises(ValueError, match="context parallelism"):
        fi.chunk_gated_delta_rule(**(kw | {"use_cp": True}), backend=NAME)


def test_streams_and_discard(sm):
    pairs = [(torch.cuda.Stream(), inputs(2113, 8)) for _ in range(2)]
    for i, (stream, kw) in enumerate(pairs):
        kw["v"].mul_(i + 1)
        kw["output_state_indices"].fill_(-1)
        kw["output_state"][2].fill_(42.0)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            run(kw, True)
    for stream, kw in pairs:
        torch.cuda.current_stream().wait_stream(stream)
        out = kw["output"].clone()
        assert (kw["output_state"][2] == 42.0).all()
        close(out, fi.chunk_gated_delta_rule(**kw, backend="flashinfer")[0])


def test_capture_uses_native(sm):
    kw = inputs(2048, 8)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        fi.chunk_gated_delta_rule(**kw, backend="flashinfer")
        run(kw, True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side):
            run(kw, False)
        kw["v"].neg_()
        graph.replay()
        got = kw["output"].clone()
        ref = fi.chunk_gated_delta_rule(**kw, backend="flashinfer")[0]
        assert torch.equal(got, ref)
    torch.cuda.current_stream().wait_stream(side)


def test_public_dispatch_without_device(monkeypatch):
    """Exercise public validation, opt-in and native fallback without a GPU."""
    from flashinfer import api_logging

    monkeypatch.setattr(api_logging, "_WARNED_EXPERIMENTAL_BACKENDS", set())
    monkeypatch.setattr(fi, "get_device_sm_count", lambda device: 170)
    monkeypatch.setattr(fi, "get_compute_capability", lambda device: (12, 0))
    monkeypatch.setattr(fi, "get_device_name", lambda device: "NVIDIA GeForce RTX 5090")
    with torch.device("meta"):
        q = torch.empty(2048, 8, 128, dtype=torch.bfloat16)
        v = torch.empty(2048, 16, 128, dtype=q.dtype)
        state = torch.empty(3, 16, 128, 128, dtype=q.dtype)
        idx = torch.empty(1, dtype=torch.int32)
        kw = dict(
            q=q,
            k=q,
            v=v,
            output=torch.empty_like(v),
            output_final_state=True,
            initial_state=state,
            output_state=state,
            cu_seqlens=torch.empty(2, dtype=torch.int32),
            g=torch.empty(2048, 16),
            beta=torch.empty(2048, 16),
            use_cp=False,
            state_indices=idx,
            output_state_indices=idx,
        )
    with (
        patch.object(fi, "chunk_gated_delta_rule_sm120") as native,
        patch.object(backend, "try_prefill", side_effect=backend._eligible) as attempt,
    ):
        fi.chunk_gated_delta_rule(**kw)
        attempt.assert_not_called()
        native.assert_called_once()
        native.reset_mock()
        with pytest.warns(api_logging.ExperimentalWarning, match=NAME) as warnings:
            for _ in range(2):
                out, final = fi.chunk_gated_delta_rule(**kw, backend=NAME)
                assert out is kw["output"] and final is state
        assert len(warnings) == 1
        native.assert_not_called()
        fi.chunk_gated_delta_rule(**kw, backend=NAME, scale=0.5)
        native.assert_called_once()
        with pytest.raises(ValueError, match="requires state_indices"):
            fi.chunk_gated_delta_rule(**(kw | {"state_indices": None}), backend=NAME)
        assert attempt.call_count == 3
