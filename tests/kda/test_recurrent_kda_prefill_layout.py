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

"""KDA input layouts preserve numerical results and caller storage contracts."""

import importlib

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from flashinfer.kda_prefill import RecurrentKDAPrefillWorkspace
from flashinfer.utils import get_compute_capability
from tests.kda.test_helpers.kda_prefill import (
    _make_inputs,
    _strict_prefill_kwargs,
    _strided_qkv,
    packed_prefill_inputs,
)

kda = importlib.import_module("flashinfer.kda")


class _RejectBetaCopies(TorchDispatchMode):
    def __init__(self, beta):
        super().__init__()
        self.storage = beta.untyped_storage().data_ptr()

    def __torch_dispatch__(self, func, types, args, kwargs):
        if func in (
            torch.ops.aten.clone.default,
            torch.ops.aten._to_copy.default,
            torch.ops.aten.copy_.default,
        ):
            assert all(
                not isinstance(arg, torch.Tensor)
                or arg.untyped_storage().data_ptr() != self.storage
                for arg in args
            ), f"beta was materialized by {func}"
        return func(*args, **(kwargs or {}))


def _inputs(device="cpu", *, strided=True):
    values = packed_prefill_inputs(device, seq_lens=[64], num_heads=4, seed=31)
    if strided:
        q = values["q"]
        projection = q.shape[2] * q.shape[3]
        carrier = torch.empty(
            (q.shape[1], 3 * projection), device=device, dtype=q.dtype
        )
        # GLM's post-convolution QKV carrier. V retains the caller's existing
        # compact conversion; this change only takes ownership of Q/K packing.
        q_view, k_view, _ = (
            part.view(q.shape) for part in carrier.split(projection, dim=-1)
        )
        q_view.copy_(q)
        k_view.copy_(values["k"])
        values.update(q=q_view, k=k_view)
    values["initial_state"] = torch.zeros(
        (1, 4, 128, 128), dtype=torch.bfloat16, device=device
    )
    values["output"] = torch.empty(
        values["q"].shape, dtype=torch.bfloat16, device=device
    )
    values["output_final_state"] = True
    return values


def _stub_auto_prefill(monkeypatch, seen):
    # These host-only tests control provider availability, not its scheduling
    # thresholds. A matching GPU test below executes the selected real kernel.
    monkeypatch.setattr(kda, "is_cute_dsl_available", lambda: False)
    monkeypatch.setattr(
        kda._kda_prefill, "_sm120_kda_prefill_is_eligible", lambda **kwargs: False
    )

    def eligible(**kwargs):
        seen["eligibility"] = kwargs
        return kwargs["q"].is_contiguous() and kwargs["k"].is_contiguous()

    def run(**kwargs):
        seen["launch"] = kwargs
        return kwargs["output"], kwargs["initial_state"]

    monkeypatch.setattr(
        kda._kda_prefill_cute, "_is_cute_dsl_kda_prefill_eligible", eligible
    )
    monkeypatch.setattr(kda._kda_prefill_cute, "_run_cute_dsl_kda_prefill", run)


@pytest.mark.parametrize("strided", [False, True])
def test_auto_prefill_packs_only_qk_when_needed(monkeypatch, strided):
    values = _inputs(strided=strided)
    seen = {}
    _stub_auto_prefill(monkeypatch, seen)
    result = kda.recurrent_kda(**values, backend="auto")
    bound = seen["launch"]
    for name in ("q", "k"):
        assert bound[name].is_contiguous()
        assert (bound[name] is values[name]) is (not strided)
        torch.testing.assert_close(bound[name], values[name], rtol=0, atol=0)
        assert seen["eligibility"][name] is bound[name]
    for name in ("v", "g", "beta", "initial_state", "output"):
        assert bound[name] is values[name]
    assert result[0] is values["output"]
    assert result[1] is values["initial_state"]


def test_cudnn_prefill_receives_original_qk_strides(monkeypatch):
    values = _inputs()
    seen = {}

    def run(q, k, v, g, beta, **kwargs):
        seen.update(q=q, k=k)
        return kwargs["output"], kwargs["initial_state"]

    monkeypatch.setattr(
        importlib.import_module("flashinfer.cudnn"), "cudnn_recurrent_kda", run
    )
    kda.recurrent_kda(**values, backend="cudnn")
    assert seen["q"] is values["q"]
    assert seen["k"] is values["k"]
    assert seen["q"].stride(1) == 3 * 4 * 128


@pytest.mark.parametrize("alias", ["q", "k"])
def test_prefill_rejects_original_input_output_alias_before_packing(monkeypatch, alias):
    values = _inputs()
    # A compact output view into the QKV allocation overlaps the original Q/K
    # span, but would not overlap newly packed Q/K copies.
    values["output"] = values[alias].as_strided(
        values[alias].shape, torch.empty(values[alias].shape).stride()
    )
    seen = {}
    _stub_auto_prefill(monkeypatch, seen)
    with pytest.raises(ValueError, match="output must not overlap"):
        kda.recurrent_kda(**values, backend="auto")
    assert not seen


def test_prefill_without_a_backend_does_not_fall_back_to_decode(monkeypatch):
    values = _inputs()
    monkeypatch.setattr(kda, "is_cute_dsl_available", lambda: False)
    monkeypatch.setattr(
        kda._kda_prefill, "_sm120_kda_prefill_is_eligible", lambda **kwargs: False
    )
    monkeypatch.setattr(
        kda._kda_prefill_cute,
        "_is_cute_dsl_kda_prefill_eligible",
        lambda **kwargs: False,
    )
    monkeypatch.setattr(
        kda._kda_prefill, "_flash_kda_prefill_is_eligible", lambda **kwargs: False
    )
    monkeypatch.setattr(
        kda._kda_decode,
        "_dispatch_recurrent_kda_decode",
        lambda **kwargs: pytest.fail("a multi-token prefill must not reach decode"),
    )
    with pytest.raises(ValueError, match="found no prefill backend"):
        kda.recurrent_kda(**values, backend="auto")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_auto_wide_head_prefill_keeps_cute_when_cake_rejects_strided_v(monkeypatch):
    device = torch.device("cuda")
    if get_compute_capability(device) not in ((10, 0), (10, 3)):
        pytest.skip("requires SM100/SM103 KDA prefill")
    # Without cuDNN the wide-head policy prefers Cake, which reads only a
    # contiguous V. CuTe DSL reads this token-strided V.
    monkeypatch.setattr(kda, "_cudnn_kda_prefill_available", lambda: False)
    values = _strict_prefill_kwargs(
        _make_inputs(
            seq_lens=(1024,),
            num_heads=96,
            packed=True,
            initial_state=True,
            seed=73,
        )
    )
    width = 96 * 128
    carrier = torch.full(
        (1, 1024, width + 8), float("nan"), dtype=torch.bfloat16, device=device
    )
    values["v"] = carrier[..., :width].view(values["v"].shape).copy_(values["v"])
    assert (
        kda._select_kda_prefill_backend(
            values["q"],
            values["initial_state"],
            values["cu_seqlens"],
            allow_cudnn=False,
        )
        == "cake"
    )
    launches = []
    run_cute = kda._kda_prefill_cute._run_cute_dsl_kda_prefill

    def record(**kwargs):
        launches.append(kwargs["v"])
        return run_cute(**kwargs)

    monkeypatch.setattr(kda._kda_prefill_cute, "_run_cute_dsl_kda_prefill", record)
    initial_state = values["initial_state"].clone()

    actual = kda.recurrent_kda(**values, output_final_state=True, backend="auto")

    assert len(launches) == 1
    assert launches[0] is values["v"]
    expected = kda.recurrent_kda(
        **dict(values, initial_state=initial_state),
        output_final_state=True,
        backend="cute-dsl",
    )
    for result, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(result, reference, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("backend", "heads", "state_dtype", "layout"),
    [
        ("auto", 4, torch.bfloat16, "token-strided"),
        ("cute-dsl", 12, torch.bfloat16, "token-strided"),
        ("cute-dsl", 12, torch.bfloat16, "many-sequences"),
        ("cute-dsl", 1, torch.bfloat16, "singleton-head"),
        ("cute-dsl", 96, torch.float32, "token-strided"),
        ("cute-dsl-persistent", 96, torch.float32, "token-strided"),
        ("cute-dsl", 12, torch.bfloat16, "transposed"),
        ("cute-dsl", 12, torch.bfloat16, "misaligned"),
    ],
)
@pytest.mark.parametrize("packed", [False, True])
def test_prefill_strided_qkv_capture_reads_changed_inputs(
    backend, heads, state_dtype, layout, packed
):
    device = torch.device("cuda")
    capability = get_compute_capability(device)
    if capability not in ((10, 0), (10, 3)):
        pytest.skip("requires SM100/SM103 KDA prefill")
    seq_lens = (33, 65) if packed else (33, 33)
    if layout == "many-sequences":
        seq_lens *= 8
    values = _strict_prefill_kwargs(
        _make_inputs(
            seq_lens=seq_lens,
            num_heads=heads,
            packed=packed,
            initial_state=True,
            state_dtype=state_dtype,
            seed=31,
        )
    )
    if layout == "singleton-head":
        beta = values["beta"]
        values["beta"] = torch.empty_strided(
            beta.shape,
            (beta.shape[1], 1, beta.shape[1]),
            dtype=beta.dtype,
            device=device,
        ).copy_(beta)
        assert values["beta"].is_contiguous()
    elif layout in ("token-strided", "many-sequences"):
        values.update(_strided_qkv(values, independent=not packed))
    elif layout in ("transposed", "misaligned"):
        for name in ("q", "k"):
            tensor = values[name]
            if layout == "transposed":
                values[name] = tensor.transpose(1, 2).contiguous().transpose(1, 2)
            else:
                batch, tokens, heads, dim = tensor.shape
                width = heads * dim
                carrier = torch.empty(
                    (batch, tokens, width + 8), dtype=tensor.dtype, device=device
                )
                values[name] = carrier[..., 1 : width + 1].view_as(tensor).copy_(tensor)
    if backend in ("cute-dsl", "cute-dsl-persistent") and layout in (
        "token-strided",
        "many-sequences",
    ):
        beta = values["beta"]
        # The fused projection's beta segment has a nonzero column offset.
        # Ordinary CuTe must also handle a non-16B-aligned base and unaligned pitch.
        offset = 8 if backend == "cute-dsl-persistent" else 1
        padding = 16 if backend == "cute-dsl-persistent" else 13
        projection = torch.empty(
            (*beta.shape[:-1], heads + padding), dtype=beta.dtype, device=device
        )
        values["beta"] = projection[..., offset : offset + heads].copy_(beta)
        assert not values["beta"].is_contiguous()
        if backend == "cute-dsl":
            assert values["beta"].data_ptr() % 16 != 0
    values["output"] = torch.empty(
        values["q"].shape, dtype=values["q"].dtype, device=device
    )
    values["output_final_state"] = True
    state_seed = values["initial_state"].clone()
    reference_state = state_seed.clone()
    reference_output = torch.empty_like(values["output"])
    workspace = RecurrentKDAPrefillWorkspace(device=device)
    reference_workspace = RecurrentKDAPrefillWorkspace(device=device)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        kda.recurrent_kda(**values, prefill_workspace=workspace, backend=backend)
        stream.synchronize()
        if backend in ("cute-dsl", "cute-dsl-persistent") and layout in (
            "token-strided",
            "many-sequences",
        ):
            from flashinfer.kda_kernels import kda_chunked_bt16
            from flashinfer.kda_kernels.persistent.forward import _COMPILED

            original_beta = values["beta"]
            compiled_before = kda_chunked_bt16.compile.cache_info().misses
            persistent_before = len(_COMPILED)
            extras = (32, 48) if backend == "cute-dsl-persistent" else (13, 29)
            for extra in extras:
                carrier = torch.empty(
                    (*original_beta.shape[:-1], heads + extra),
                    dtype=original_beta.dtype,
                    device=device,
                )
                pitched_beta = carrier[..., :heads].copy_(original_beta)
                with _RejectBetaCopies(pitched_beta):
                    kda.recurrent_kda(
                        **dict(values, beta=pitched_beta),
                        prefill_workspace=workspace,
                        backend=backend,
                    )
                assert kda_chunked_bt16.compile.cache_info().misses == compiled_before
                assert len(_COMPILED) == persistent_before
            # Persistent capture pins the exact warmed tensors.
            kda.recurrent_kda(**values, prefill_workspace=workspace, backend=backend)
        values["initial_state"].copy_(state_seed)
        graph = torch.cuda.CUDAGraph()
        with _RejectBetaCopies(values["beta"]), torch.cuda.graph(graph, stream=stream):
            result = kda.recurrent_kda(
                **values, prefill_workspace=workspace, backend=backend
            )
        # Replay must read the current views, including auto's captured Q/K copies.
        for delta in (0.0, 0.125):
            values["q"].add_(delta)
            values["k"].sub_(delta)
            values["v"].add_(delta)
            values["beta"].sub_(delta)
            reference_state.copy_(state_seed)
            reference = dict(
                values,
                q=values["q"].contiguous(),
                k=values["k"].contiguous(),
                v=values["v"].contiguous(),
                beta=values["beta"].contiguous(),
                initial_state=reference_state,
                output=reference_output,
            )
            expected = kda.recurrent_kda(
                **reference, prefill_workspace=reference_workspace, backend=backend
            )
            churn = [
                torch.empty_like(reference["q"]).fill_(float("nan")) for _ in range(4)
            ]
            values["initial_state"].copy_(state_seed)
            values["output"].fill_(float("nan"))
            graph.replay()
            stream.synchronize()
            for actual, target in zip(result, expected, strict=True):
                assert torch.isfinite(actual).all()
                tolerance = 1e-2 if backend == "auto" else 0
                torch.testing.assert_close(
                    actual, target, rtol=tolerance, atol=tolerance
                )
            del churn


@pytest.mark.parametrize("backend", ["cute-dsl", "cute-dsl-persistent"])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cute_prefill_qkv_token_pitch_above_int32_bytes(backend):
    device = torch.device("cuda")
    if get_compute_capability(device) not in ((10, 0), (10, 3)):
        pytest.skip("requires SM100/SM103 KDA prefill")
    inputs = _make_inputs(
        seq_lens=(2,),
        num_heads=8,
        packed=True,
        initial_state=True,
        state_dtype=torch.float32
        if backend == "cute-dsl-persistent"
        else torch.bfloat16,
        seed=61,
    )
    pitch = 2**30 + 8
    qkv = {
        name: torch.empty_strided(
            inputs[name].shape,
            (1, pitch, 128, 1),
            dtype=inputs[name].dtype,
            device=device,
        ).copy_(inputs[name])
        for name in ("q", "k", "v")
    }
    qkv["beta"] = torch.empty_strided(
        inputs["beta"].shape,
        (1, pitch, 1),
        dtype=inputs["beta"].dtype,
        device=device,
    ).copy_(inputs["beta"])
    expected = kda.recurrent_kda(
        **_strict_prefill_kwargs(
            dict(inputs, initial_state=inputs["initial_state"].clone())
        ),
        output_final_state=True,
        backend=backend,
    )
    actual = kda.recurrent_kda(
        **_strict_prefill_kwargs(dict(inputs, **qkv)),
        output_final_state=True,
        backend=backend,
    )
    torch.cuda.synchronize()
    for result, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(result, reference, rtol=0, atol=0)


def _beta_ending_at_unmapped_page(beta, mappings):
    """Copy beta to a 16B-aligned address that ends just before an unmapped page."""
    from cuda.bindings import driver

    def check(result):
        assert result[0] == driver.CUresult.CUDA_SUCCESS, result
        return result[1] if len(result) > 1 else None

    prop = driver.CUmemAllocationProp()
    prop.type = driver.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
    prop.location.type = driver.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    prop.location.id = beta.device.index
    granularity = check(
        driver.cuMemGetAllocationGranularity(
            prop,
            driver.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM,
        )
    )
    # Reserve two pages and map only the first.
    address = int(check(driver.cuMemAddressReserve(2 * granularity, 0, 0, 0)))
    handle = check(driver.cuMemCreate(granularity, prop, 0))
    check(driver.cuMemMap(address, granularity, 0, handle, 0))
    mappings.append((address, granularity, handle, check))
    access = driver.CUmemAccessDesc()
    access.location = prop.location
    access.flags = driver.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
    check(driver.cuMemSetAccess(address, granularity, [access], 1))
    nbytes = beta.numel() * beta.element_size()

    class Buffer:
        __cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (address + (granularity - nbytes) // 16 * 16, False),
            "version": 3,
        }

    placed = torch.as_tensor(Buffer(), device=beta.device).view(beta.dtype)
    return placed.view(beta.shape).copy_(beta)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("seq_lens", [(16, 4, 5), (2,)])
@pytest.mark.parametrize("heads", [6, 9, 12])
def test_cute_engine_reads_no_beta_past_its_end(heads, seq_lens):
    """heads % 8 != 0 and T % g != 0: the packed beta TMA stays within beta."""
    from cuda.bindings import driver

    from flashinfer.kda_prefill_cute import force_route

    device = torch.device("cuda")
    if get_compute_capability(device) not in ((10, 0), (10, 3)):
        pytest.skip("requires SM100/SM103 KDA prefill")
    # g = 4, 8, 2 for heads 6, 9, 12. 25 tokens leave a partial packed row; a single
    # 2-token sequence is fewer than one packed row (T < g) for heads 6 and 9.
    inputs = _make_inputs(
        seq_lens=seq_lens,
        num_heads=heads,
        packed=True,
        initial_state=True,
        seed=1901,
    )
    mappings = []
    try:
        beta = _beta_ending_at_unmapped_page(inputs["beta"], mappings)
        with force_route("engine"):
            expected = kda.recurrent_kda(
                **_strict_prefill_kwargs(
                    dict(inputs, initial_state=inputs["initial_state"].clone())
                ),
                output_final_state=True,
                backend="cute-dsl",
            )
            actual = kda.recurrent_kda(
                **_strict_prefill_kwargs(dict(inputs, beta=beta)),
                output_final_state=True,
                backend="cute-dsl",
            )
    finally:
        torch.cuda.synchronize()
        for address, granularity, handle, check in mappings:
            check(driver.cuMemUnmap(address, granularity))
            check(driver.cuMemRelease(handle))
            check(driver.cuMemAddressFree(address, 2 * granularity))
    for result, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(result, reference, rtol=0, atol=0)


def test_cute_beta_layout_helper_rejects_invalid_views():
    from flashinfer.kda_prefill import _supports_cute_beta_layout

    # Non-unit head stride
    non_unit_head = torch.empty((1, 16, 8)).transpose(1, 2)
    assert not _supports_cute_beta_layout(non_unit_head)
    # Overlapping token rows (stride(1) < heads)
    overlapping = torch.empty(64).as_strided((1, 8, 8), (64, 4, 1))
    assert not _supports_cute_beta_layout(overlapping)
    # Non-flattenable batch (stride(0) != T * stride(1))
    gap_batch = torch.empty((2, 16, 8))[:, :8, :]
    assert not _supports_cute_beta_layout(gap_batch)
    # Valid contiguous singleton-head view with non-standard inner stride
    singleton = torch.empty_strided((1, 16, 1), (16, 1, 16))
    assert singleton.is_contiguous()
    assert _supports_cute_beta_layout(singleton)


def test_auto_prefill_keeps_strided_beta_off_cute_dsl(monkeypatch):
    values = _inputs(strided=False)
    # Build a valid row-strided beta view (pitch > heads, unit head stride).
    beta_backing = torch.empty(
        (values["beta"].shape[0], values["beta"].shape[1], values["beta"].shape[2] + 8),
        dtype=values["beta"].dtype,
    )
    values["beta"] = beta_backing[:, :, : values["beta"].shape[2]]
    assert not values["beta"].is_contiguous()

    seen_auto = {}
    _stub_auto_prefill(monkeypatch, seen_auto)
    kda.recurrent_kda(**values, backend="auto")
    assert seen_auto["eligibility"]["allow_strided_beta"] is False

    seen_explicit = {}
    _stub_auto_prefill(monkeypatch, seen_explicit)
    kda.recurrent_kda(**values, backend="cute-dsl")
    assert seen_explicit["eligibility"]["allow_strided_beta"] is True
