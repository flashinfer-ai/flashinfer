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

Public-route suite of the Cake FP8 MLA paged decode on Rubin:
``flashinfer.mla.trtllm_batch_decode_with_kv_cache_mla(..., backend="cake")``
on SM107 against an FP32 reference (default BF16 output, returned LSE and its
bases), the route's refusals and its experimental warning around them,
the launches of each LSE base and the prepared core entry (GPU, SM107); the
SM107 hand-off to the package and the core entry's warning (CPU).  The package's own suite is
``test_cake_rubin_mla_fp8_decode.py``.
"""

import math
import subprocess
import sys
import warnings

import pytest
import torch

import flashinfer
from flashinfer import api_logging
from flashinfer.api_logging import ExperimentalWarning
from flashinfer.mla import _core as core
from flashinfer.utils import get_compute_capability

ROPE = 64
# Tolerances of the decode (P is E4M3 and the softmax runs in FP16): O 0.1 / 0.1,
# the base-2 LSE 0.05 + 0.01 |lse|.
O_ATOL = O_RTOL = 0.1
LSE_ATOL, LSE_RTOL = 0.05, 0.01
WORKSPACE_BYTES = 128 << 20


def _device_or_skip() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    device = torch.device("cuda", torch.cuda.current_device())
    if tuple(get_compute_capability(device)) != (10, 7):
        pytest.skip("backend='cake' routes FP8 MLA decode to Rubin on SM107 only")
    return device


_WORKSPACE: dict = {}


def _workspace(device: torch.device) -> torch.Tensor:
    # Zero on first use and kept for this decode alone (the merge flags).
    if device not in _WORKSPACE:
        _WORKSPACE[device] = torch.zeros(
            WORKSPACE_BYTES, dtype=torch.uint8, device=device
        )
    return _WORKSPACE[device]


def _fi_lengths(batch: int, max_len: int) -> list[int]:
    """The KV lengths ``tests/attention/test_trtllm_gen_mla.py`` draws."""
    torch.manual_seed(42)
    lens = [int(torch.randint(1, max_len, (1,)).item()) for _ in range(batch)]
    lens[-1] = max_len
    return lens


def _case(heads, latent, q_len, lens, page, device, *, codes=True, seed=0):
    g = torch.Generator(device=device).manual_seed(seed)
    batch = len(lens)
    width = -(-max(lens) // page)
    pages = batch * width
    dim = latent + ROPE

    def draw(*shape):
        if codes:  # integers in [-2, 2], exact in E4M3
            x = torch.randint(-2, 3, shape, device=device, generator=g).float()
        else:
            x = torch.randn(shape, device=device, generator=g)
        return x.to(torch.float8_e4m3fn)

    query = draw(batch, q_len, heads, dim)
    kv = draw(pages, page, dim)
    table = (
        torch.randperm(pages, device=device, generator=g)
        .to(torch.int32)
        .view(batch, width)
    )
    seq = torch.tensor(lens, device=device, dtype=torch.int32)
    return query, kv, table, seq


def _reference(query, kv, table, lens, sm_scale, o_scale=1.0):
    """FP32 reference: token s of q_len sees the first n - (q_len - 1) + s keys;
    the LSE is base 2 of the scaled logits."""
    batch, q_len, heads, dim = query.shape
    latent = dim - ROPE
    page = kv.shape[1]
    q = query.float()
    flat = kv.float()
    out = torch.empty(batch, q_len, heads, latent, device=query.device)
    lse = torch.empty(batch, q_len, heads, device=query.device)
    for b, n in enumerate(lens):
        pages = table[b, : -(-n // page)].long()
        keys = flat[pages].reshape(-1, dim)[:n]
        s = torch.einsum("shd,kd->shk", q[b], keys) * (sm_scale * math.log2(math.e))
        visible = n - (q_len - 1) + torch.arange(q_len, device=query.device)
        live = torch.arange(n, device=query.device)[None, :] < visible[:, None]
        s = s.masked_fill(~live[:, None, :], -math.inf)
        top = s.amax(-1, keepdim=True)
        p = torch.exp2(s - top)
        total = p.sum(-1, keepdim=True)
        out[b] = (p @ keys[:, :latent]) / total * o_scale
        lse[b] = (top + torch.log2(total)).squeeze(-1)
    return out, lse


def _check(out, lse, ref_out, ref_lse):
    want = ref_out
    if out.dtype == torch.float8_e4m3fn:
        want = ref_out.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    torch.testing.assert_close(out.float(), want, atol=O_ATOL, rtol=O_RTOL)
    if lse is not None:
        torch.testing.assert_close(lse, ref_lse, atol=LSE_ATOL, rtol=LSE_RTOL)


def _decode(query, kv, table, seq, max_len, **kwargs):
    latent = query.shape[-1] - ROPE
    return flashinfer.mla.trtllm_batch_decode_with_kv_cache_mla(
        query=query,
        kv_cache=kv,
        workspace_buffer=_workspace(query.device),
        qk_nope_head_dim=128 if latent == 512 else 64,
        kv_lora_rank=latent,
        qk_rope_head_dim=ROPE,
        block_tables=table,
        seq_lens=seq,
        max_seq_len=max_len,
        backend="cake",
        use_fp16_softmax=True,
        **kwargs,
    )


# --------------------------------------------------------------------------- GPU


# The layer dimensions, batch sizes, page sizes and query tokens of
# test_trtllm_batch_decode_mla that the decode serves (kv_lora_rank 256 at
# page 64 only), KV lengths drawn as there (maximum 1024).
@pytest.mark.parametrize(
    "heads,latent,page",
    [(128, 512, 32), (128, 512, 64), (64, 512, 32), (64, 512, 64), (32, 256, 64)],
)
@pytest.mark.parametrize("batch", [1, 16])
@pytest.mark.parametrize("q_len", [1, 2])
@pytest.mark.parametrize("scale", [1.0, 0.5])
def test_route_matches_reference(heads, latent, page, batch, q_len, scale):
    device = _device_or_skip()
    lens = _fi_lengths(batch, 1024)
    lens = [max(n, q_len) for n in lens]
    query, kv, table, seq = _case(heads, latent, q_len, lens, page, device)
    sm_scale = scale / math.sqrt(128 + 64)
    out, lse = _decode(
        query,
        kv,
        table,
        seq,
        1024,
        bmm1_scale=sm_scale,
        bmm2_scale=1.0,
        return_lse=True,
    )
    assert out.dtype == torch.bfloat16
    _check(out, lse, *_reference(query, kv, table, lens, sm_scale))


def test_lse_bases():
    device = _device_or_skip()
    lens = [700, 2000]
    query, kv, table, seq = _case(128, 512, 1, lens, 64, device)
    _, base2 = _decode(query, kv, table, seq, 2000, bmm1_scale=0.0416, return_lse=True)
    _, base_e = _decode(
        query,
        kv,
        table,
        seq,
        2000,
        bmm1_scale=0.0416,
        return_lse=True,
        return_lse_base="basee",
    )
    torch.testing.assert_close(base_e, base2 * math.log(2.0), rtol=1e-6, atol=1e-6)


def test_a_longer_max_seq_len_gets_its_own_plan():
    # q_len 2 at 129 keys plans token 0 one 128-key tile and token 1 two; at
    # 200 keys token 0 needs two.  A plan cached at 129 must not serve 200.
    device = _device_or_skip()
    sm_scale = 1.0 / math.sqrt(128 + 64)
    for n in (129, 200):
        lens = [n] * 3
        query, kv, table, seq = _case(128, 512, 2, lens, 64, device, codes=False)
        out, lse = _decode(
            query,
            kv,
            table,
            seq,
            n,
            bmm1_scale=sm_scale,
            bmm2_scale=1.0,
            return_lse=True,
        )
        _check(out, lse, *_reference(query, kv, table, lens, sm_scale))


@pytest.mark.parametrize(
    ("batch", "q_len"),
    [(2, 2), (80, 16)],
    ids=["split_items", "items_whole"],
)
def test_many_max_seq_lens_keep_few_plans(batch, q_len):
    # One process, many distinct max_seq_len: the route plans each at a bound
    # (uniform_bound) and keeps one plan per bound, every call still exact.
    # 80 requests of 16 tokens are 1280 items, at least 12 per cluster: a
    # power-of-two bound.  Every request is max_seq_len long, the worst case.
    from flashinfer.experimental.cake_rubin_mla_fp8_decode import cake_backend

    device = _device_or_skip()
    sm_scale = 1.0 / math.sqrt(128 + 64)
    clusters = cake_backend.device_clusters(device.index)
    items = batch * q_len
    lengths = sorted(
        {*range(q_len, 1300, 23), *(2**k + d for k in range(7, 11) for d in (-1, 0, 1))}
    )
    if items >= cake_backend.DEAL_ITEMS_PER_CLUSTER * clusters:
        lengths = lengths[::4]
    before = set(cake_backend._UNIFORM_PLANS)
    bounds = set()
    for n in lengths:
        lens = [n] * batch
        query, kv, table, seq = _case(128, 512, q_len, lens, 64, device, seed=n)
        out, lse = _decode(
            query,
            kv,
            table,
            seq,
            n,
            bmm1_scale=sm_scale,
            bmm2_scale=1.0,
            return_lse=True,
        )
        _check(out, lse, *_reference(query, kv, table, lens, sm_scale))
        bounds.add(
            cake_backend.uniform_bound(
                n,
                batch,
                clusters,
                seq_q=q_len,
                heads=128,
                latent=512,
                deal=items >= cake_backend.DEAL_ITEMS_PER_CLUSTER * clusters,
            )
        )
    added = set(cake_backend._UNIFORM_PLANS) - before
    tile_counts = {-(-n // 128) for n in lengths}
    assert len(added) <= len(bounds) < len(tile_counts)
    if items >= cake_backend.DEAL_ITEMS_PER_CLUSTER * clusters:
        assert bounds <= {1 << k for k in range(7, 12)}


def test_more_token_groups_than_clusters():
    # 128 query tokens at 128 heads are 128 work items of one request, more
    # than the device's clusters: each item is planned on its own.
    device = _device_or_skip()
    lens = [256]
    query, kv, table, seq = _case(128, 512, 128, lens, 64, device)
    sm_scale = 1.0 / math.sqrt(128 + 64)
    out, lse = _decode(
        query,
        kv,
        table,
        seq,
        256,
        bmm1_scale=sm_scale,
        bmm2_scale=1.0,
        return_lse=True,
    )
    _check(out, lse, *_reference(query, kv, table, lens, sm_scale))


def test_flat_lse_buffer():
    # A preallocated LSE of [batch * q_len, num_heads] is filled in place.
    device = _device_or_skip()
    lens = [700, 2000]
    query, kv, table, seq = _case(64, 512, 2, lens, 32, device)
    sm_scale = 1.0 / math.sqrt(128 + 64)
    flat = torch.full((2 * 2, 64), float("nan"), device=device)
    out, lse = _decode(
        query,
        kv,
        table,
        seq,
        2000,
        bmm1_scale=sm_scale,
        bmm2_scale=1.0,
        lse=flat,
        return_lse=True,
    )
    assert lse is flat
    ref_out, ref_lse = _reference(query, kv, table, lens, sm_scale)
    _check(out, lse.view(2, 2, 64), ref_out, ref_lse)


@pytest.mark.parametrize(
    "heads,latent,page,kwargs,match",
    [
        (24, 512, 64, {}, "power of two"),
        (32, 256, 32, {}, "no program"),
        (128, 512, 64, {"use_fp16_softmax": None}, "use_fp16_softmax=True"),
        (128, 512, 64, {"enable_pdl": True}, "enable_pdl"),
        (128, 512, 64, {"skip_softmax_threshold_scale_factor": 1e-3}, "skip_softmax"),
        (128, 512, 64, {"uses_shared_paged_kv_idx": False}, "uses_shared_paged_kv_idx"),
        (128, 512, 64, {"bmm1_scale": "tensor"}, "host float"),
    ],
)
def test_refusals_name_the_reason(heads, latent, page, kwargs, match):
    device = _device_or_skip()
    query, kv, table, seq = _case(heads, latent, 1, [256, 256], page, device)
    args = dict(bmm1_scale=0.0416, bmm2_scale=1.0, use_fp16_softmax=True)
    args.update(kwargs)
    if args["bmm1_scale"] == "tensor":
        args["bmm1_scale"] = torch.tensor(0.0416, device=device)
    with pytest.raises(ValueError, match=match):
        flashinfer.mla.trtllm_batch_decode_with_kv_cache_mla(
            query=query,
            kv_cache=kv,
            workspace_buffer=_workspace(device),
            qk_nope_head_dim=128,
            kv_lora_rank=latent,
            qk_rope_head_dim=ROPE,
            block_tables=table,
            seq_lens=seq,
            max_seq_len=256,
            backend="cake",
            **args,
        )


def test_refuses_packed_variable_queries():
    device = _device_or_skip()
    query, kv, table, seq = _case(128, 512, 2, [256, 256], 64, device)
    with pytest.raises(ValueError, match="cum_seq_lens_q"):
        _decode(
            query.view(4, 128, 576),
            kv,
            table,
            seq,
            256,
            bmm1_scale=0.0416,
            cum_seq_lens_q=torch.tensor([0, 2, 4], dtype=torch.int32, device=device),
            max_q_len=2,
        )


def _experimental(seen):
    return [w for w in seen if issubclass(w.category, ExperimentalWarning)]


def test_a_refused_call_leaves_the_experimental_warning(monkeypatch):
    # The warning comes after every check: a refused call (24 heads) neither
    # emits nor consumes it, and the first accepted call emits it once.
    monkeypatch.setattr(api_logging, "_WARNED_EXPERIMENTAL_BACKENDS", set())
    device = _device_or_skip()
    refused = _case(24, 512, 1, [256, 256], 64, device)
    accepted = _case(128, 512, 1, [256, 256], 64, device)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="power of two"):
            _decode(*refused, 256, bmm1_scale=0.0416)
        assert not _experimental(seen)
        _decode(*accepted, 256, bmm1_scale=0.0416)
        _decode(*accepted, 256, bmm1_scale=0.0416)
    assert len(_experimental(seen)) == 1


def test_the_experimental_warning_as_an_error(monkeypatch):
    # With the warning an error, a refused call still raises its ValueError,
    # and the first accepted call raises the warning before it launches.
    monkeypatch.setattr(api_logging, "_WARNED_EXPERIMENTAL_BACKENDS", set())
    device = _device_or_skip()
    refused = _case(24, 512, 1, [256, 256], 64, device)
    query, kv, table, seq = _case(128, 512, 1, [256, 256], 64, device)
    out = torch.full((2, 1, 128, 512), math.nan, dtype=torch.bfloat16, device=device)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ExperimentalWarning)
        with pytest.raises(ValueError, match="power of two"):
            _decode(*refused, 256, bmm1_scale=0.0416)
        with pytest.raises(ExperimentalWarning):
            _decode(query, kv, table, seq, 256, bmm1_scale=0.0416, out=out)
        torch.cuda.synchronize()
        assert bool(out.isnan().all())
        _decode(query, kv, table, seq, 256, bmm1_scale=0.0416, out=out)
    _check(out, None, *_reference(query, kv, table, [256, 256], 0.0416))


def test_the_binding_checks_come_before_the_experimental_warning(monkeypatch):
    # A CPU block_tables passes the route's argument checks but not the
    # binding's: the package refuses it before the launch, so the warning is
    # neither emitted nor consumed, and as an error it does not replace the
    # refusal.
    monkeypatch.setattr(api_logging, "_WARNED_EXPERIMENTAL_BACKENDS", set())
    device = _device_or_skip()
    query, kv, table, seq = _case(128, 512, 1, [256, 256], 64, device)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="block_tables must be contiguous on"):
            _decode(query, kv, table.cpu(), seq, 256, bmm1_scale=0.0416)
    assert not _experimental(seen)
    assert not api_logging._WARNED_EXPERIMENTAL_BACKENDS
    with warnings.catch_warnings():
        warnings.simplefilter("error", ExperimentalWarning)
        with pytest.raises(ValueError, match="seq_lens must be contiguous on"):
            _decode(query, kv, table, seq.cpu(), 256, bmm1_scale=0.0416)


def test_the_decode_is_one_launch():
    # The decode is one kernel; a natural-log LSE adds the route's conversion.
    device = _device_or_skip()
    query, kv, table, seq = _case(128, 512, 1, [256, 256], 64, device)

    def kernels(base):
        _decode(query, kv, table, seq, 256, bmm1_scale=0.0416, return_lse=True)
        torch.cuda.synchronize()
        activity = [torch.profiler.ProfilerActivity.CUDA]
        with torch.profiler.profile(activities=activity) as prof:
            _decode(
                query,
                kv,
                table,
                seq,
                256,
                bmm1_scale=0.0416,
                return_lse=True,
                return_lse_base=base,
            )
            torch.cuda.synchronize()
        return [
            e.name
            for e in prof.events()
            if e.device_type == torch.autograd.DeviceType.CUDA
        ]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        base2, basee = kernels("base2"), kernels("basee")
    assert len(base2) == 1 and "cake_rubin_mla_fp8_decode" in base2[0]
    assert len(basee) == 2 and basee[0] == base2[0]


def test_the_prepared_core_entry_matches_the_reference():
    device = _device_or_skip()
    lens = [256, 300]
    query, kv, table, seq = _case(128, 512, 2, lens, 64, device)
    out = torch.empty(2, 2, 128, 512, dtype=torch.bfloat16, device=device)
    lse = torch.empty(2, 2, 128, device=device)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalWarning)
        runner = flashinfer.mla.prepare_cake_mla_fp8_paged_decode(
            query,
            kv,
            table,
            seq,
            300,
            out,
            _workspace(device),
            bmm1_scale=0.0416,
            bmm2_scale=1.0,
            lse=lse,
            seq_lens_host=lens,
        )
    runner.launch()
    _check(out, lse, *_reference(query, kv, table, lens, 0.0416))


# --------------------------------------------------------------------------- CPU


def test_route_hands_sm107_to_the_rubin_package(monkeypatch):
    seen = {}

    def fake(**kwargs):
        seen.update(kwargs)
        return "rubin"

    monkeypatch.setattr(core, "_cake_mla_is_rubin", lambda device: True)
    monkeypatch.setattr(core, "_cake_rubin_mla_fp8_decode", fake)
    query = torch.empty(2, 1, 128, 576, dtype=torch.float8_e4m3fn)
    result = flashinfer.mla.trtllm_batch_decode_with_kv_cache_mla(
        query=query,
        kv_cache=torch.empty(4, 64, 576, dtype=torch.float8_e4m3fn),
        workspace_buffer=torch.empty(16, dtype=torch.uint8),
        qk_nope_head_dim=128,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        block_tables=torch.zeros(2, 2, dtype=torch.int32),
        seq_lens=torch.full((2,), 128, dtype=torch.int32),
        max_seq_len=128,
        backend="cake",
        use_fp16_softmax=False,
    )
    assert result == "rubin" and seen["query"] is query


_CORE_ENTRY_SCRIPT = """
import warnings
import flashinfer.mla as mla
from flashinfer.api_logging import ExperimentalWarning
from flashinfer.experimental.cake_rubin_mla_fp8_decode import cake_backend

calls = []
cake_backend.prepare_rubin_mla_fp8_paged_decode = lambda *a, **k: calls.append((a, k))
with warnings.catch_warnings(record=True) as seen:
    warnings.simplefilter("always")
    for _ in range(2):
        mla.prepare_cake_mla_fp8_paged_decode(
            *range(7), bmm1_scale=0.5, bmm2_scale=2.0, seq_lens_host=[3]
        )
warned = [w for w in seen if issubclass(w.category, ExperimentalWarning)]
assert mla.prepare_cake_mla_fp8_paged_decode.is_experimental
assert len(warned) == 1, [str(w.message) for w in warned]
assert calls == [
    (tuple(range(7)), dict(bmm1_scale=0.5, bmm2_scale=2.0, lse=None, seq_lens_host=[3]))
] * 2
"""


def test_the_prepared_core_entry_is_experimental():
    # The documented page-128 entry is a core API: its first call warns once,
    # and it hands its arguments to the package (a fresh process, so the
    # warning is its first).
    subprocess.run([sys.executable, "-c", _CORE_ENTRY_SCRIPT], check=True)
