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

from types import SimpleNamespace

import pytest
import torch

from flashinfer.kda_kernels import kda_replayssm_spec_fold as kda_fold
from flashinfer.kda_kernels.kda_replayssm_spec_fold import (
    commit_kda_replayssm_fold_sm103,
    kda_replayssm_fold_sm103_supported,
    prepare_kda_replayssm_fold_sm103,
)

_CAPABILITY = torch.cuda.get_device_capability() if torch.cuda.is_available() else None
_IS_SM103 = _CAPABILITY == (10, 3)

requires_sm103 = pytest.mark.skipif(
    not _IS_SM103, reason="KDA ReplaySSM SM103 fold kernel requires SM103 (10, 3)"
)


class _FakeCudaTensor:
    """Minimal tensor metadata stand-in for testing CUDA/layout guards on CPU."""

    def __init__(
        self,
        shape,
        strides,
        dtype,
        *,
        is_cuda=True,
        device=None,
        ptr=0x1000,
    ):
        self.shape = tuple(shape)
        self._strides = tuple(strides)
        self.ndim = len(self.shape)
        self.dtype = dtype
        self.is_cuda = is_cuda
        self.device = (
            torch.device("cuda:0" if is_cuda else "cpu") if device is None else device
        )
        self._ptr = ptr

    def stride(self, dim):
        return self._strides[dim]

    def data_ptr(self):
        return self._ptr

    def to(self, dtype):
        return _FakeCudaTensor(
            self.shape,
            self._strides,
            dtype,
            is_cuda=self.is_cuda,
            device=self.device,
            ptr=self._ptr,
        )


def _contig_strides(shape):
    strides = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        strides[i] = strides[i + 1] * shape[i + 1]
    return tuple(strides)


def _make_fake_inputs(
    *,
    num_layers=2,
    state_slots=6,
    ring_slots=4,
    num_k_heads=4,
    num_v_heads=8,
    max_cache_len=8,
    k_dim=128,
    v_dim=128,
    kv_dtype=torch.bfloat16,
):
    state_shape = (num_layers, state_slots, num_v_heads, v_dim, k_dim)
    rawv_shape = (num_layers, ring_slots, num_v_heads, max_cache_len, v_dim)
    rawk_shape = (num_layers, ring_slots, num_k_heads, max_cache_len, k_dim)
    gk_shape = (num_layers, ring_slots, num_v_heads, max_cache_len, k_dim)
    beta_shape = (num_layers, ring_slots, num_v_heads, max_cache_len)
    return dict(
        checkpoint_state=_FakeCudaTensor(
            state_shape, _contig_strides(state_shape), torch.float32
        ),
        rawv_cache=_FakeCudaTensor(rawv_shape, _contig_strides(rawv_shape), kv_dtype),
        rawk_cache=_FakeCudaTensor(rawk_shape, _contig_strides(rawk_shape), kv_dtype),
        gk_cache=_FakeCudaTensor(gk_shape, _contig_strides(gk_shape), torch.float32),
        beta_cache=_FakeCudaTensor(
            beta_shape, _contig_strides(beta_shape), torch.float32
        ),
        max_cache_len=max_cache_len,
        num_k_heads=num_k_heads,
    )


def _reference_kda_fold(
    checkpoint_state: torch.Tensor,
    rawv_cache: torch.Tensor,
    rawk_cache: torch.Tensor,
    gk_cache: torch.Tensor,
    beta_cache: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    accept_lens: torch.Tensor,
    *,
    track_state_indices=None,
    track_steps=None,
    use_qk_l2norm_in_kernel: bool = True,
    null_block_id: int = -1,
    ring_indices=None,
) -> torch.Tensor:
    """Exact FP64 reference matching the KDA ReplaySSM recurrent state fold."""
    out = checkpoint_state.detach().clone().double()
    num_layers, _, hv, _, _ = out.shape
    num_k_heads = rawk_cache.shape[2]
    gqa = hv // num_k_heads
    batch_size = ssm_state_indices.shape[0]
    has_track = track_state_indices is not None and track_steps is not None

    for i_n in range(batch_size):
        state_idx = int(ssm_state_indices[i_n].item())
        if state_idx <= null_block_id:
            continue
        ring_idx = (
            int(ring_indices[i_n].item()) if ring_indices is not None else state_idx
        )
        if ring_indices is not None and ring_idx < 0:
            continue
        n_commit = int(accept_lens[i_n].item())
        if n_commit <= 0:
            continue
        track_idx = int(track_state_indices[i_n].item()) if has_track else null_block_id
        track_step = int(track_steps[i_n].item()) if has_track else -1

        for i_layer in range(num_layers):
            for i_hv in range(hv):
                i_h = i_hv // gqa
                h = out[i_layer, state_idx, i_hv].clone()
                for t in range(n_commit):
                    k_t = rawk_cache[i_layer, ring_idx, i_h, t].double()
                    if use_qk_l2norm_in_kernel:
                        k_t = k_t / torch.sqrt((k_t * k_t).sum() + 1e-6)
                    g_t = torch.exp(gk_cache[i_layer, ring_idx, i_hv, t].double())
                    v_t = rawv_cache[i_layer, ring_idx, i_hv, t].double()
                    beta_t = beta_cache[i_layer, ring_idx, i_hv, t].double()
                    h = h * g_t[None, :]
                    dot = (h * k_t[None, :]).sum(dim=-1)
                    dv = (v_t - dot) * beta_t
                    h = h + dv[:, None] * k_t[None, :]
                    if (
                        has_track
                        and t == track_step
                        and track_idx > null_block_id
                        and 0 <= track_step < n_commit
                    ):
                        out[i_layer, track_idx, i_hv] = h.clone()
                out[i_layer, state_idx, i_hv] = h
    return out.float()


def _fake_cached_loader(fn, currsize: int):
    class _Loader:
        def __call__(self):
            return fn()

        def cache_info(self):
            return SimpleNamespace(currsize=currsize)

    return _Loader()


def _mutated_fake_inputs(key: str, **tensor_kwargs):
    inputs = _make_fake_inputs()
    orig = inputs[key]
    inputs[key] = _FakeCudaTensor(
        tensor_kwargs.get("shape", orig.shape),
        tensor_kwargs.get("strides", orig._strides),
        tensor_kwargs.get("dtype", orig.dtype),
        is_cuda=tensor_kwargs.get("is_cuda", orig.is_cuda),
        device=tensor_kwargs.get("device", orig.device),
        ptr=tensor_kwargs.get("ptr", orig._ptr),
    )
    return inputs


@pytest.mark.cpu_only
def test_supported_guards_shapes_strides_dtypes_alignment_and_arch(monkeypatch):
    monkeypatch.setattr(kda_fold, "get_compute_capability", lambda _dev: (10, 3))

    for kv_dtype in (torch.bfloat16, torch.float16, torch.float32):
        for max_cache_len in (1, 8, 16):
            assert kda_replayssm_fold_sm103_supported(
                **_make_fake_inputs(max_cache_len=max_cache_len, kv_dtype=kv_dtype)
            )

    for bad_kw in (
        dict(max_cache_len=0),
        dict(max_cache_len=17),
        dict(k_dim=64),
        dict(v_dim=64),
        dict(num_k_heads=3, num_v_heads=8),
    ):
        assert not kda_replayssm_fold_sm103_supported(**_make_fake_inputs(**bad_kw))

    base = _make_fake_inputs()
    rk_s = base["rawk_cache"]._strides
    st_s = base["checkpoint_state"]._strides
    for key, overrides in (
        ("rawk_cache", dict(strides=(rk_s[0], rk_s[1], 16 * 128, 128, 1))),
        ("rawk_cache", dict(strides=(rk_s[0], rk_s[1], rk_s[2], 256, 1))),
        ("checkpoint_state", dict(strides=(st_s[0], st_s[1] + 2, st_s[2], 128, 1))),
        ("checkpoint_state", dict(ptr=0x1004)),
        ("rawk_cache", dict(dtype=torch.float16)),
        ("beta_cache", dict(is_cuda=False)),
        ("beta_cache", dict(device=torch.device("cuda:1"))),
    ):
        assert not kda_replayssm_fold_sm103_supported(
            **_mutated_fake_inputs(key, **overrides)
        )

    monkeypatch.setattr(kda_fold, "get_compute_capability", lambda _dev: (10, 0))
    assert not kda_replayssm_fold_sm103_supported(**_make_fake_inputs())
    assert kda_replayssm_fold_sm103_supported(**_make_fake_inputs(), check_arch=False)


@pytest.mark.cpu_only
def test_commit_normalizes_mixed_index_dtypes_and_validates_contracts(monkeypatch):
    monkeypatch.setattr(kda_fold, "get_compute_capability", lambda _dev: (10, 3))
    monkeypatch.setattr(kda_fold, "_is_stream_capturing_for_device", lambda _dev: False)

    captured = {}
    monkeypatch.setattr(
        kda_fold,
        "_get_module",
        _fake_cached_loader(
            lambda: SimpleNamespace(
                kda_replayssm_fold_sm103_run=lambda *a: captured.setdefault("args", a)
            ),
            currsize=1,
        ),
    )

    inputs = _make_fake_inputs(max_cache_len=8, num_k_heads=4)
    ssm_idx = _FakeCudaTensor((2,), (1,), torch.int64)
    acc = _FakeCudaTensor((2,), (1,), torch.int32)
    trk = _FakeCudaTensor((2,), (1,), torch.int32)
    stp = _FakeCudaTensor((2,), (1,), torch.int32)
    rng = _FakeCudaTensor((2,), (1,), torch.int32)

    commit_kda_replayssm_fold_sm103(
        **inputs,
        ssm_state_indices=ssm_idx,
        accept_lens=acc,
        track_state_indices=trk,
        track_steps=stp,
        ring_indices=rng,
        null_block_id=0,
        variant=4,
    )
    for tensor_arg in captured["args"][5:10]:
        assert tensor_arg.dtype == torch.int64
    assert captured["args"][10:] == (8, 4, 0, True, 4)

    captured.clear()
    empty_idx = _FakeCudaTensor((0,), (1,), torch.int32)
    commit_kda_replayssm_fold_sm103(
        **inputs, ssm_state_indices=empty_idx, accept_lens=empty_idx
    )
    assert "args" not in captured

    with pytest.raises(ValueError, match="variant"):
        commit_kda_replayssm_fold_sm103(
            **inputs, ssm_state_indices=ssm_idx, accept_lens=acc, variant=7
        )
    with pytest.raises(ValueError, match="together"):
        commit_kda_replayssm_fold_sm103(
            **inputs,
            ssm_state_indices=ssm_idx,
            accept_lens=acc,
            track_state_indices=trk,
            track_steps=None,
        )


@pytest.mark.cpu_only
def test_refuses_cold_compile_under_cuda_graph_capture(monkeypatch):
    monkeypatch.setattr(kda_fold, "get_compute_capability", lambda _dev: (10, 3))
    monkeypatch.setattr(kda_fold, "_is_stream_capturing_for_device", lambda _dev: True)
    monkeypatch.setattr(
        kda_fold,
        "_get_module",
        _fake_cached_loader(lambda: pytest.fail("must not compile"), currsize=0),
    )

    inputs = _make_fake_inputs()
    idx = _FakeCudaTensor((2,), (1,), torch.int32)
    with pytest.raises(RuntimeError, match="CUDA-graph capture"):
        commit_kda_replayssm_fold_sm103(
            **inputs, ssm_state_indices=idx, accept_lens=idx
        )
    with pytest.raises(RuntimeError, match="CUDA-graph capture"):
        prepare_kda_replayssm_fold_sm103(torch.device("cuda:0"))
    with pytest.raises(ValueError, match="CUDA device"):
        prepare_kda_replayssm_fold_sm103(torch.device("cpu"))


@pytest.mark.cpu_only
def test_jit_spec_uses_sm103a_without_fast_math_and_reference_sanity(monkeypatch):
    import flashinfer.jit.core as jit_core
    from flashinfer.jit.kda_replayssm_spec_fold import (
        gen_kda_replayssm_spec_fold_sm103_module,
    )

    monkeypatch.setattr(jit_core, "check_cuda_arch", lambda: None)
    spec = gen_kda_replayssm_spec_fold_sm103_module()
    assert spec.name == "kda_replayssm_spec_fold_sm103"
    assert len(spec.sources) == 1
    assert spec.sources[0].name == "kda_replayssm_spec_fold_sm103.cu"
    assert spec.sources[0].exists()
    assert any("sm_103a" in flag for flag in spec.extra_cuda_cflags)
    assert "-use_fast_math" not in spec.extra_cuda_cflags

    # Smoke-test the FP64 reference on CPU with track snapshots, null slot, and
    # separate ring_indices so any typo in the reference fails on CPU CI too.
    state = torch.zeros((1, 4, 2, 128, 128), dtype=torch.float32)
    rawv = torch.ones((1, 2, 2, 4, 128), dtype=torch.bfloat16)
    rawk = torch.ones((1, 2, 1, 4, 128), dtype=torch.bfloat16)
    gk = torch.zeros((1, 2, 2, 4, 128), dtype=torch.float32)
    beta = torch.full((1, 2, 2, 4), 0.5, dtype=torch.float32)
    out = _reference_kda_fold(
        state,
        rawv,
        rawk,
        gk,
        beta,
        torch.tensor([1, 0], dtype=torch.int32),
        torch.tensor([2, 2], dtype=torch.int32),
        track_state_indices=torch.tensor([2, 3], dtype=torch.int32),
        track_steps=torch.tensor([0, 0], dtype=torch.int32),
        use_qk_l2norm_in_kernel=True,
        null_block_id=0,
        ring_indices=torch.tensor([1, 0], dtype=torch.int32),
    )
    assert torch.all(out[0, 0] == 0.0)
    assert torch.all(out[0, 3] == 0.0)
    assert out[0, 2].abs().max() > 0.0
    assert out[0, 1].abs().max() > out[0, 2].abs().max()


def _make_cuda_case(
    *,
    num_layers=2,
    state_slots=10,
    ring_slots=10,
    batch=4,
    num_k_heads=2,
    num_v_heads=8,
    max_cache_len=8,
    kv_dtype=torch.bfloat16,
    idx_dtype=torch.int32,
    separate_ring=False,
    with_track=False,
    null_block_id=0,
    seed=1234,
):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    state = (
        torch.randn(
            (num_layers, state_slots, num_v_heads, 128, 128),
            dtype=torch.float32,
            device="cuda",
            generator=gen,
        )
        * 0.1
    )
    rawv = (
        torch.randn(
            (num_layers, ring_slots, num_v_heads, max_cache_len, 128),
            dtype=torch.float32,
            device="cuda",
            generator=gen,
        ).to(kv_dtype)
        * 0.1
    )
    rawk = (
        torch.randn(
            (num_layers, ring_slots, num_k_heads, max_cache_len, 128),
            dtype=torch.float32,
            device="cuda",
            generator=gen,
        ).to(kv_dtype)
        * 0.1
    )
    gk = (
        -torch.rand(
            (num_layers, ring_slots, num_v_heads, max_cache_len, 128),
            dtype=torch.float32,
            device="cuda",
            generator=gen,
        )
        * 2.0
    )
    beta = torch.rand(
        (num_layers, ring_slots, num_v_heads, max_cache_len),
        dtype=torch.float32,
        device="cuda",
        generator=gen,
    )
    # Include a null slot and a zero-accept request alongside active requests.
    state_indices = torch.tensor(
        [1, 3, null_block_id, 5][:batch], dtype=idx_dtype, device="cuda"
    )
    accept_lens = torch.tensor(
        [max_cache_len, max(1, max_cache_len // 2), 2, 0][:batch],
        dtype=idx_dtype,
        device="cuda",
    )
    ring_indices = None
    if separate_ring:
        ring_indices = torch.tensor(
            [ring_slots - 1, 0, -1, 1][:batch], dtype=idx_dtype, device="cuda"
        )
    track_indices = None
    track_steps = None
    if with_track:
        track_indices = torch.tensor(
            [7, 8, null_block_id, 9][:batch], dtype=idx_dtype, device="cuda"
        )
        track_steps = torch.tensor(
            [max(0, max_cache_len - 2), 0, 0, -1][:batch],
            dtype=idx_dtype,
            device="cuda",
        )
    return dict(
        checkpoint_state=state,
        rawv_cache=rawv,
        rawk_cache=rawk,
        gk_cache=gk,
        beta_cache=beta,
        ssm_state_indices=state_indices,
        accept_lens=accept_lens,
        max_cache_len=max_cache_len,
        num_k_heads=num_k_heads,
        track_state_indices=track_indices,
        track_steps=track_steps,
        null_block_id=null_block_id,
        ring_indices=ring_indices,
    )


def _run_reference(case: dict, *, use_l2norm: bool = True, rawv_override=None):
    return _reference_kda_fold(
        case["checkpoint_state"],
        case["rawv_cache"] if rawv_override is None else rawv_override,
        case["rawk_cache"],
        case["gk_cache"],
        case["beta_cache"],
        case["ssm_state_indices"],
        case["accept_lens"],
        track_state_indices=case["track_state_indices"],
        track_steps=case["track_steps"],
        use_qk_l2norm_in_kernel=use_l2norm,
        null_block_id=case["null_block_id"],
        ring_indices=case["ring_indices"],
    )


@requires_sm103
@pytest.mark.parametrize("variant", [0, 1, 2, 3, 4, 5, 6])
def test_cuda_sm103_variants_numerical_parity(variant):
    case = _make_cuda_case(
        max_cache_len=6, kv_dtype=torch.bfloat16, with_track=True, seed=100 + variant
    )
    ref = _run_reference(case, use_l2norm=True)
    commit_kda_replayssm_fold_sm103(
        **case, use_qk_l2norm_in_kernel=True, variant=variant
    )
    torch.testing.assert_close(case["checkpoint_state"], ref, atol=1e-4, rtol=1e-4)


@requires_sm103
@pytest.mark.parametrize(
    "max_cache_len,kv_dtype,idx_dtype,use_l2norm,separate_ring,with_track",
    [
        (4, torch.bfloat16, torch.int32, True, False, False),
        (8, torch.float16, torch.int64, True, True, True),
        (16, torch.float32, torch.int32, False, True, True),
        (6, torch.bfloat16, torch.int64, False, False, True),
    ],
)
def test_cuda_sm103_configs_and_ring_indices_parity(
    max_cache_len, kv_dtype, idx_dtype, use_l2norm, separate_ring, with_track
):
    case = _make_cuda_case(
        state_slots=12,
        ring_slots=5 if separate_ring else 12,
        max_cache_len=max_cache_len,
        kv_dtype=kv_dtype,
        idx_dtype=idx_dtype,
        separate_ring=separate_ring,
        with_track=with_track,
        null_block_id=-1 if not with_track else 0,
    )
    ref = _run_reference(case, use_l2norm=use_l2norm)
    commit_kda_replayssm_fold_sm103(**case, use_qk_l2norm_in_kernel=use_l2norm)
    torch.testing.assert_close(case["checkpoint_state"], ref, atol=1e-4, rtol=1e-4)


@requires_sm103
def test_cuda_sm103_respects_non_default_stream():
    prepare_kda_replayssm_fold_sm103()
    case = _make_cuda_case(max_cache_len=4, batch=2, with_track=False, seed=77)
    rawv_target = case["rawv_cache"].clone()
    case["rawv_cache"].zero_()
    ref = _run_reference(case, use_l2norm=True, rawv_override=rawv_target)

    custom_stream = torch.cuda.Stream()
    custom_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(custom_stream):
        torch.cuda._sleep(5_000_000)
        case["rawv_cache"].copy_(rawv_target)
        commit_kda_replayssm_fold_sm103(**case, use_qk_l2norm_in_kernel=True)
    torch.cuda.current_stream().wait_stream(custom_stream)
    torch.testing.assert_close(case["checkpoint_state"], ref, atol=1e-4, rtol=1e-4)
