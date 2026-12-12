# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

import flashinfer.gdn_decode as gdn_decode
from flashinfer.jit import cake_gdn as cake_gdn
from flashinfer.gdn_decode import (
    gated_delta_rule_decode as public_nontranspose_decode,
    gated_delta_rule_decode_pretranspose as public_pretranspose_decode,
)


_HEAD_SIZE = 128
_SCALE = _HEAD_SIZE**-0.5


def _exact_qk_l2norm(value: torch.Tensor) -> torch.Tensor:
    value_f32 = value.float()
    denominator = torch.sqrt(
        torch.sum(value_f32 * value_f32, dim=-1, keepdim=True) + 1e-6
    )
    return value_f32 / denominator


def _arch() -> cake_gdn.CakeGDNArch:
    if not torch.cuda.is_available():
        pytest.skip("Cake GDN requires CUDA")
    major, minor = torch.cuda.get_device_capability()
    try:
        return cake_gdn.arch_for_compute_capability(major, minor)
    except cake_gdn.CakeGDNUnsupportedError as error:
        pytest.skip(str(error))


@pytest.fixture(autouse=True)
def _require_cake_gdn_arch():
    _arch()


def _make_inputs(batch_size: int) -> dict[str, torch.Tensor]:
    torch.manual_seed(2026)
    device = torch.device("cuda")
    num_q_heads, num_v_heads = 16, 32
    tensors = {
        "q": torch.randn(
            batch_size,
            1,
            num_q_heads,
            _HEAD_SIZE,
            device=device,
            dtype=torch.bfloat16,
        ),
        "k": torch.randn(
            batch_size,
            1,
            num_q_heads,
            _HEAD_SIZE,
            device=device,
            dtype=torch.bfloat16,
        ),
        "v": torch.randn(
            batch_size,
            1,
            num_v_heads,
            _HEAD_SIZE,
            device=device,
            dtype=torch.bfloat16,
        ),
        "state": (
            torch.randn(
                batch_size,
                num_v_heads,
                _HEAD_SIZE,
                _HEAD_SIZE,
                device=device,
                dtype=torch.float32,
            )
            * 0.01
        ).contiguous(),
        "A_log": (
            torch.randn(num_v_heads, device=device, dtype=torch.float32) * 0.1
        ).contiguous(),
        "a": (
            torch.randn(batch_size, 1, num_v_heads, device=device, dtype=torch.float32)
            * 0.1
        )
        .to(torch.bfloat16)
        .contiguous(),
        "dt_bias": (
            torch.randn(num_v_heads, device=device, dtype=torch.float32) * 0.1
        ).contiguous(),
        "b": torch.randn(
            batch_size, 1, num_v_heads, device=device, dtype=torch.bfloat16
        ).contiguous(),
        "out": torch.zeros(
            batch_size,
            1,
            num_v_heads,
            _HEAD_SIZE,
            device=device,
            dtype=torch.bfloat16,
        ),
    }
    tensors["q"][0, 0, 0].zero_()
    tensors["k"][0, 0, 0].zero_()
    tensors["q"][0, 0, 0, 0] = 2.0**-10
    tensors["k"][0, 0, 0, 0] = 2.0**-10
    return tensors


def _reference(
    tensors: dict[str, torch.Tensor], initial_state: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    q = tensors["q"].squeeze(1).float().repeat_interleave(2, dim=1)
    k = tensors["k"].squeeze(1).float().repeat_interleave(2, dim=1)
    v = tensors["v"].squeeze(1).float()
    q = _exact_qk_l2norm(q) * _SCALE
    k = _exact_qk_l2norm(k)
    alpha = torch.exp(
        -torch.exp(tensors["A_log"])
        * torch.nn.functional.softplus(
            tensors["a"].squeeze(1).float() + tensors["dt_bias"]
        )
    )
    beta = torch.sigmoid(tensors["b"].squeeze(1).float())
    decayed = initial_state.float() * alpha[:, :, None, None]
    v_delta = (v - torch.einsum("bhk,bhkv->bhv", k, decayed)) * beta[:, :, None]
    state = decayed + k.unsqueeze(-1) * v_delta.unsqueeze(-2)
    out = torch.einsum("bhk,bhkv->bhv", q, state)
    return out.unsqueeze(1).to(torch.bfloat16).contiguous(), state.contiguous()


def _route(batch_size: int):
    return cake_gdn.select_cake_gdn_decode_variant(
        arch=_arch(),
        batch_size=batch_size,
        io_dtype="bfloat16",
        state_dtype="float32",
        head_size=_HEAD_SIZE,
        layout="nontranspose",
        num_k_heads=16,
        num_q_heads=16,
        num_v_heads=32,
        scale=_SCALE,
        seq_len=1,
        use_qk_l2norm=True,
    )


def _load(batch_size: int):
    route = _route(batch_size)
    return route, cake_gdn.load_cake_gdn_kernel(route.variant_name, _arch())


def _make_prefill_inputs() -> dict[str, torch.Tensor]:
    torch.manual_seed(2027)
    device = torch.device("cuda")
    num_seqs, seq_len = 4, 64
    num_q_heads, num_v_heads = 4, 8
    total_tokens = num_seqs * seq_len
    tensors = {
        "q": _exact_qk_l2norm(
            torch.randn(
                total_tokens,
                num_q_heads,
                _HEAD_SIZE,
                device=device,
                dtype=torch.float32,
            )
        ).to(torch.bfloat16),
        "k": _exact_qk_l2norm(
            torch.randn(
                total_tokens,
                num_q_heads,
                _HEAD_SIZE,
                device=device,
                dtype=torch.float32,
            )
        ).to(torch.bfloat16),
        "v": torch.randn(
            total_tokens,
            num_v_heads,
            _HEAD_SIZE,
            device=device,
            dtype=torch.bfloat16,
        ),
        "gate": torch.rand(
            total_tokens, num_v_heads, device=device, dtype=torch.float32
        ),
        "beta": torch.rand(
            total_tokens, num_v_heads, device=device, dtype=torch.float32
        ),
        "cu_seqlens": torch.arange(
            0,
            total_tokens + 1,
            seq_len,
            device=device,
            dtype=torch.int32,
        ),
        "out": torch.zeros(
            total_tokens,
            num_v_heads,
            _HEAD_SIZE,
            device=device,
            dtype=torch.bfloat16,
        ),
    }
    tensors["empty_i32"] = torch.empty(1, dtype=torch.int32, device=device)
    tensors["empty_state"] = torch.empty(1, dtype=torch.float32, device=device)
    tensors["tensormap_workspace"] = torch.empty(
        4 * 8 * 2 * 4 * 128, dtype=torch.uint8, device=device
    )
    return tensors


def _prefill_reference(tensors: dict[str, torch.Tensor]) -> torch.Tensor:
    reference_path = Path(__file__).with_name("reference_delta_rule.py")
    spec = importlib.util.spec_from_file_location(
        "_flashinfer_gdn_reference_delta_rule", reference_path
    )
    assert spec is not None and spec.loader is not None
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    output, _ = reference.blockwise_delta_rule(
        tensors["q"].float(),
        tensors["k"].float(),
        tensors["v"].float(),
        [64, 64, 64, 64],
        block_size=64,
        scale_factor=_SCALE,
        alpha=tensors["gate"],
        beta=tensors["beta"],
        state_dtype=torch.float32,
    )
    return output.to(torch.bfloat16)


def _load_prefill():
    route = cake_gdn.select_cake_gdn_prefill_variant(
        arch=_arch(),
        io_dtype="bfloat16",
        state_dtype="float32",
        num_seqs=4,
        total_seq_len=256,
        max_seq_len=64,
        num_q_heads=4,
        num_k_heads=4,
        num_v_heads=8,
        use_initial_state=False,
        store_final_state=False,
        checkpoint_every_n_tokens=0,
        use_state_indices=False,
        gates_present=True,
    )
    return route, cake_gdn.load_cake_gdn_kernel(route.variant_name, _arch())


def test_exported_dynamic_non_power_of_two_prefill_host_contract_compiles() -> None:
    route = cake_gdn.select_cake_gdn_prefill_variant(
        arch=_arch(),
        io_dtype="float16",
        state_dtype="float32",
        num_seqs=1,
        total_seq_len=64,
        max_seq_len=64,
        num_q_heads=3,
        num_k_heads=3,
        num_v_heads=3,
        use_initial_state=False,
        store_final_state=True,
        checkpoint_every_n_tokens=0,
        use_state_indices=False,
        gates_present=True,
    )

    assert route.route_id == "flashinfer.gdn_prefill.noncp.dvsplit"
    cake_gdn.load_cake_gdn_kernel(route.variant_name, _arch())


def _launch_prefill(
    entry,
    tensors: dict[str, torch.Tensor],
    *,
    num_v_heads: int = 8,
    tensormap_workspace: torch.Tensor | None = None,
) -> None:
    total_tiles = 4 * 8 * 2
    grid_x = total_tiles
    workspace = (
        tensors["tensormap_workspace"]
        if tensormap_workspace is None
        else tensormap_workspace
    )
    entry(
        tensors["q"],
        tensors["k"],
        tensors["v"],
        tensors["out"],
        tensors["gate"],
        tensors["beta"],
        tensors["cu_seqlens"],
        tensors["empty_i32"],
        tensors["empty_state"],
        tensors["empty_state"],
        tensors["empty_state"],
        tensors["empty_i32"],
        workspace,
        8 * _HEAD_SIZE * _HEAD_SIZE,
        8 * _HEAD_SIZE * _HEAD_SIZE,
        0,
        _SCALE,
        4,
        # Launch ABI v2: total_tokens (4 sequences of 64) after num_seqs.
        4 * 64,
        4,
        num_v_heads,
        total_tiles,
        grid_x,
        1,
        1,
    )


def _launch(
    entry,
    tensors: dict[str, torch.Tensor],
    batch_size: int,
    *,
    state: torch.Tensor | None = None,
    grid_x: int | None = None,
) -> None:
    # The grid is ``blocks_per_state`` CTAs per state head; the count is the selected
    # record's (the CC 10.7 small band runs the four-CTA body), never re-derived here.
    blocks_per_state = cake_gdn.cake_gdn_nontranspose_fp32_t1_ctas_per_state(
        _route(batch_size).variant_name
    )
    entry(
        tensors["q"],
        tensors["k"],
        tensors["v"],
        state if state is not None else tensors["state"],
        tensors["A_log"],
        tensors["a"],
        tensors["dt_bias"],
        tensors["b"],
        tensors["out"],
        grid_x if grid_x is not None else batch_size * 32 * blocks_per_state,
        1,
        1,
    )


def _make_fp32_mtp_inputs(*, batch_size: int, seq_len: int) -> dict[str, torch.Tensor]:
    torch.manual_seed(2040 + batch_size + seq_len)
    device = torch.device("cuda")
    num_q_heads, num_v_heads = 16, 32
    packed_qkv = torch.empty(
        batch_size,
        seq_len,
        (2 * num_q_heads + num_v_heads) * _HEAD_SIZE,
        device=device,
        dtype=torch.bfloat16,
    )
    q_flat, k_flat, v_flat = packed_qkv.split(
        (
            num_q_heads * _HEAD_SIZE,
            num_q_heads * _HEAD_SIZE,
            num_v_heads * _HEAD_SIZE,
        ),
        dim=-1,
    )
    q = q_flat.view(batch_size, seq_len, num_q_heads, _HEAD_SIZE)
    k = k_flat.view(batch_size, seq_len, num_q_heads, _HEAD_SIZE)
    v = v_flat.view(batch_size, seq_len, num_v_heads, _HEAD_SIZE)
    q.normal_()
    k.normal_()
    v.normal_()
    q[0, 0, 0].zero_()
    k[0, 0, 0].zero_()
    q[0, 0, 0, 0] = 2.0**-10
    k[0, 0, 0, 0] = 2.0**-10
    packed_gates = torch.empty(
        batch_size,
        seq_len,
        2 * num_v_heads + 7,
        device=device,
        dtype=torch.bfloat16,
    )
    a = packed_gates[..., :num_v_heads]
    b = packed_gates[..., num_v_heads : 2 * num_v_heads]
    a.normal_().mul_(0.1)
    b.normal_()

    pool_size = max(9, 3 * batch_size)
    state_backing = torch.randn(
        pool_size,
        2 * num_v_heads,
        _HEAD_SIZE,
        _HEAD_SIZE,
        device=device,
        dtype=torch.float32,
    ).mul_(0.01)
    state = state_backing[:, ::2]
    if batch_size <= 4:
        initial_state_indices = torch.tensor(
            (8, 3, -1, 1)[:batch_size], device=device, dtype=torch.int32
        )
        output_state_indices = torch.tensor(
            (2, 4, -1, 6)[:batch_size], device=device, dtype=torch.int32
        )
    else:
        initial_state_indices = (
            torch.arange(batch_size, device=device, dtype=torch.int32) * 3
        )
        output_state_indices = initial_state_indices + 1
        initial_state_indices[2] = -1
        output_state_indices[2] = -1
    return {
        "q": q,
        "k": k,
        "v": v,
        "state": state,
        "state_backing": state_backing,
        "A_log": torch.randn(num_v_heads, device=device, dtype=torch.float32).mul_(0.1),
        "a": a,
        "dt_bias": torch.randn(num_v_heads, device=device, dtype=torch.float32).mul_(
            0.1
        ),
        "b": b,
        "out": torch.full(
            (batch_size, seq_len, num_v_heads, _HEAD_SIZE),
            7.5,
            device=device,
            dtype=torch.bfloat16,
        ),
        "intermediate_state": torch.full(
            (
                batch_size,
                seq_len,
                num_v_heads,
                _HEAD_SIZE,
                _HEAD_SIZE,
            ),
            3.25,
            device=device,
            dtype=torch.float32,
        ),
        "initial_state_indices": initial_state_indices,
        "output_state_indices": output_state_indices,
    }


def _fp32_mtp_reference(
    tensors: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    active_indices = tensors["initial_state_indices"].long().clamp_min(0)
    state = tensors["state"].index_select(0, active_indices).float()
    outputs = []
    checkpoints = []
    for token in range(tensors["q"].shape[1]):
        q = _exact_qk_l2norm(tensors["q"][:, token]).repeat_interleave(2, dim=1)
        k = _exact_qk_l2norm(tensors["k"][:, token]).repeat_interleave(2, dim=1)
        alpha = torch.exp(
            -torch.exp(tensors["A_log"])
            * torch.nn.functional.softplus(
                tensors["a"][:, token].float() + tensors["dt_bias"]
            )
        )
        beta = torch.sigmoid(tensors["b"][:, token].float())
        state = state * alpha[:, :, None, None]
        v_delta = (
            tensors["v"][:, token].float() - torch.einsum("bhvk,bhk->bhv", state, k)
        ) * beta[:, :, None]
        state = state + v_delta.unsqueeze(-1) * k.unsqueeze(-2)
        outputs.append(
            torch.einsum("bhvk,bhk->bhv", state, q * _SCALE).to(torch.bfloat16)
        )
        checkpoints.append(state.clone())
    return (
        torch.stack(outputs, dim=1),
        torch.stack(checkpoints, dim=1),
        state,
    )


def _load_fp32_mtp(*, batch_size: int, seq_len: int):
    disable_state_update = seq_len == 2
    route = cake_gdn.select_cake_gdn_decode_variant(
        arch=_arch(),
        batch_size=batch_size,
        io_dtype="bfloat16",
        state_dtype="float32",
        head_size=_HEAD_SIZE,
        layout="pretranspose",
        num_k_heads=16,
        num_q_heads=16,
        num_v_heads=32,
        scale=_SCALE,
        seq_len=seq_len,
        use_qk_l2norm=True,
        strided_inputs=True,
        disable_state_update=disable_state_update,
        cache_intermediate_states=True,
        cache_steps=seq_len,
    )
    return route, cake_gdn.load_cake_gdn_kernel(route.variant_name, _arch())


def _launch_fp32_mtp(
    entry,
    tensors: dict[str, torch.Tensor],
    *,
    batch_size: int,
    seq_len: int,
    grid_x: int | None = None,
) -> None:
    grid_scale = 512 if seq_len == 2 else 256 if batch_size == 4 else 64
    args = (
        tensors["q"],
        tensors["k"],
        tensors["v"],
        tensors["state"],
        tensors["A_log"],
        tensors["a"],
        tensors["dt_bias"],
        tensors["b"],
        tensors["out"],
        tensors["intermediate_state"],
        tensors["initial_state_indices"],
    )
    if seq_len == 4:
        args += (tensors["output_state_indices"],)
    entry(
        *args,
        grid_x if grid_x is not None else batch_size * grid_scale,
        1,
        1,
    )


def _assert_fp32_mtp_result(
    tensors: dict[str, torch.Tensor],
    expected: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    disable_state_update: bool,
    backing_before: torch.Tensor,
) -> None:
    expected_out, expected_cache, expected_final = expected
    active = torch.where(tensors["initial_state_indices"] >= 0)[0]
    padding = torch.where(tensors["initial_state_indices"] < 0)[0]
    torch.testing.assert_close(
        tensors["out"].index_select(0, active).float(),
        expected_out.index_select(0, active).float(),
        atol=1e-2,
        rtol=1e-2,
    )
    torch.testing.assert_close(
        tensors["intermediate_state"].index_select(0, active),
        expected_cache.index_select(0, active),
        atol=1e-3,
        rtol=1e-3,
    )
    if padding.numel():
        assert torch.all(tensors["out"].index_select(0, padding) == 7.5)
        assert torch.all(tensors["intermediate_state"].index_select(0, padding) == 3.25)
    if disable_state_update:
        assert torch.equal(tensors["state_backing"], backing_before)
    else:
        write_indices = tensors["output_state_indices"].index_select(0, active).long()
        torch.testing.assert_close(
            tensors["state"].index_select(0, write_indices),
            expected_final.index_select(0, active),
            atol=1e-3,
            rtol=1e-3,
        )
        touched = torch.zeros(
            tensors["state"].shape[0], device=tensors["state"].device, dtype=torch.bool
        )
        touched[write_indices] = True
        assert torch.equal(tensors["state"][~touched], backing_before[:, ::2][~touched])
        assert torch.equal(tensors["state_backing"][:, 1::2], backing_before[:, 1::2])


def test_exported_prefill_raw_abi_rejects_metadata_mismatch() -> None:
    tensors = _make_prefill_inputs()
    _, entry = _load_prefill()

    with pytest.raises(ValueError, match="sequence/head counts"):
        _launch_prefill(entry, tensors, num_v_heads=4)
    with pytest.raises(ValueError, match="tensormap_workspace is too small"):
        _launch_prefill(
            entry,
            tensors,
            tensormap_workspace=tensors["tensormap_workspace"][:1],
        )


def test_exported_decode_raw_abi_rejects_shape_and_grid_mismatch() -> None:
    batch_size = 1
    tensors = _make_inputs(batch_size)
    _, entry = _load(batch_size)

    with pytest.raises(ValueError, match="state shape"):
        _launch(entry, tensors, batch_size, state=tensors["state"][:0])
    with pytest.raises(ValueError, match="decode grid"):
        _launch(entry, tensors, batch_size, grid_x=255)


def test_exported_fp32_mtp_raw_abi_rejects_cache_and_grid_mismatch() -> None:
    tensors = _make_fp32_mtp_inputs(batch_size=1, seq_len=2)
    _, entry = _load_fp32_mtp(batch_size=1, seq_len=2)
    cache = tensors["intermediate_state"]
    tensors["intermediate_state"] = cache[:, :1]
    with pytest.raises(ValueError, match="intermediate_state shape"):
        _launch_fp32_mtp(entry, tensors, batch_size=1, seq_len=2)
    tensors["intermediate_state"] = cache
    with pytest.raises(ValueError, match="FP32 MTP grid"):
        _launch_fp32_mtp(entry, tensors, batch_size=1, seq_len=2, grid_x=511)


@pytest.mark.parametrize(("batch_size", "seq_len"), [(1, 2), (4, 4), (16, 4), (64, 4)])
def test_exported_fp32_mtp_rows_match_torch_on_caller_stream(
    batch_size: int, seq_len: int
) -> None:
    tensors = _make_fp32_mtp_inputs(batch_size=batch_size, seq_len=seq_len)
    backing_before = tensors["state_backing"].clone()
    expected = _fp32_mtp_reference(tensors)
    route, entry = _load_fp32_mtp(batch_size=batch_size, seq_len=seq_len)
    assert f"t{seq_len}" in route.route_id
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        _launch_fp32_mtp(entry, tensors, batch_size=batch_size, seq_len=seq_len)
    stream.synchronize()
    _assert_fp32_mtp_result(
        tensors,
        expected,
        disable_state_update=seq_len == 2,
        backing_before=backing_before,
    )


@pytest.mark.parametrize(("batch_size", "seq_len"), [(1, 2), (4, 4), (16, 4)])
def test_exported_fp32_mtp_variants_are_cuda_graph_safe(
    batch_size: int, seq_len: int
) -> None:
    tensors = _make_fp32_mtp_inputs(batch_size=batch_size, seq_len=seq_len)
    backing_before = tensors["state_backing"].clone()
    expected = _fp32_mtp_reference(tensors)
    _, entry = _load_fp32_mtp(batch_size=batch_size, seq_len=seq_len)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        _launch_fp32_mtp(entry, tensors, batch_size=batch_size, seq_len=seq_len)
    stream.synchronize()
    tensors["state_backing"].copy_(backing_before)
    tensors["out"].fill_(7.5)
    tensors["intermediate_state"].fill_(3.25)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        _launch_fp32_mtp(entry, tensors, batch_size=batch_size, seq_len=seq_len)
    graph.replay()
    stream.synchronize()
    _assert_fp32_mtp_result(
        tensors,
        expected,
        disable_state_update=seq_len == 2,
        backing_before=backing_before,
    )


def _make_bf16_serving_inputs(
    *,
    batch_size: int,
    seq_len: int,
    num_q_heads: int,
    num_v_heads: int,
    strided_inputs: bool,
    cache_steps: int,
    pack_gates: bool = True,
) -> dict[str, object]:
    torch.manual_seed(2030 + seq_len + num_v_heads)
    device = torch.device("cuda")
    if strided_inputs:
        packed_qkv = torch.empty(
            batch_size,
            seq_len,
            2 * num_q_heads * _HEAD_SIZE + num_v_heads * _HEAD_SIZE,
            device=device,
            dtype=torch.bfloat16,
        )
        q_flat, k_flat, v_flat = packed_qkv.split(
            (
                num_q_heads * _HEAD_SIZE,
                num_q_heads * _HEAD_SIZE,
                num_v_heads * _HEAD_SIZE,
            ),
            dim=-1,
        )
        q = q_flat.view(batch_size, seq_len, num_q_heads, _HEAD_SIZE)
        k = k_flat.view(batch_size, seq_len, num_q_heads, _HEAD_SIZE)
        v = v_flat.view(batch_size, seq_len, num_v_heads, _HEAD_SIZE)
        q.normal_()
        k.normal_()
        v.normal_()
        if pack_gates:
            packed_gates = torch.empty(
                batch_size,
                seq_len,
                2 * num_v_heads + 7,
                device=device,
                dtype=torch.bfloat16,
            )
            a = packed_gates[..., :num_v_heads]
            b = packed_gates[..., num_v_heads : 2 * num_v_heads]
            a.normal_().mul_(0.1)
            b.normal_()
        else:
            a = torch.randn(
                batch_size,
                seq_len,
                num_v_heads,
                device=device,
                dtype=torch.bfloat16,
            ).mul_(0.1)
            b = torch.randn(
                batch_size,
                seq_len,
                num_v_heads,
                device=device,
                dtype=torch.bfloat16,
            )
    else:
        q = torch.randn(
            batch_size,
            seq_len,
            num_q_heads,
            _HEAD_SIZE,
            device=device,
            dtype=torch.bfloat16,
        )
        k = torch.randn_like(q)
        v = torch.randn(
            batch_size,
            seq_len,
            num_v_heads,
            _HEAD_SIZE,
            device=device,
            dtype=torch.bfloat16,
        )
        a = (
            torch.randn(
                batch_size,
                seq_len,
                num_v_heads,
                device=device,
                dtype=torch.float32,
            )
            * 0.1
        ).to(torch.bfloat16)
        b = torch.randn(
            batch_size,
            seq_len,
            num_v_heads,
            device=device,
            dtype=torch.bfloat16,
        )

    q[0, 0, 0].zero_()
    k[0, 0, 0].zero_()
    q[0, 0, 0, 0] = 2.0**-10
    k[0, 0, 0, 0] = 2.0**-10

    pool_size = 2 * batch_size + 2
    state_backing = (
        torch.randn(
            pool_size,
            num_v_heads + 1,
            _HEAD_SIZE,
            _HEAD_SIZE,
            device=device,
            dtype=torch.bfloat16,
        )
        * 0.01
    )
    state = state_backing[:, :num_v_heads]
    state[0].zero_()
    initial_state_indices = torch.arange(
        1,
        2 * batch_size,
        2,
        device=device,
        dtype=torch.int32,
    )
    output_state_indices = initial_state_indices + 1
    cache = (
        torch.full(
            (
                batch_size,
                cache_steps,
                num_v_heads,
                _HEAD_SIZE,
                _HEAD_SIZE,
            ),
            3.25,
            device=device,
            dtype=torch.bfloat16,
        )
        if cache_steps
        else None
    )
    return {
        "q": q,
        "k": k,
        "v": v,
        "state": state,
        "state_backing": state_backing,
        "A_log": (
            torch.randn(num_v_heads, device=device, dtype=torch.float32) * 0.1
        ).contiguous(),
        "a": a,
        "dt_bias": (
            torch.randn(num_v_heads, device=device, dtype=torch.float32) * 0.1
        ).contiguous(),
        "b": b,
        "out": torch.zeros(
            batch_size,
            seq_len,
            num_v_heads,
            _HEAD_SIZE,
            device=device,
            dtype=torch.bfloat16,
        ),
        "intermediate_state": cache,
        "initial_state_indices": initial_state_indices,
        "output_state_indices": output_state_indices,
    }


def _bf16_serving_reference(
    tensors: dict[str, object],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    q_all = tensors["q"]
    k_all = tensors["k"]
    v_all = tensors["v"]
    state_pool = tensors["state"]
    indices = tensors["initial_state_indices"]
    assert isinstance(q_all, torch.Tensor)
    assert isinstance(k_all, torch.Tensor)
    assert isinstance(v_all, torch.Tensor)
    assert isinstance(state_pool, torch.Tensor)
    assert isinstance(indices, torch.Tensor)
    state = state_pool.index_select(0, indices.long()).float()
    num_v_heads = v_all.shape[2]
    repeats = num_v_heads // q_all.shape[2]
    outputs = []
    checkpoints = []
    for token in range(q_all.shape[1]):
        q = _exact_qk_l2norm(q_all[:, token])
        k = _exact_qk_l2norm(k_all[:, token])
        q = q.repeat_interleave(repeats, dim=1) * _SCALE
        k = k.repeat_interleave(repeats, dim=1)
        a = tensors["a"]
        b = tensors["b"]
        A_log = tensors["A_log"]
        dt_bias = tensors["dt_bias"]
        assert isinstance(a, torch.Tensor)
        assert isinstance(b, torch.Tensor)
        assert isinstance(A_log, torch.Tensor)
        assert isinstance(dt_bias, torch.Tensor)
        alpha = torch.exp(
            -torch.exp(A_log)
            * torch.nn.functional.softplus(a[:, token].float() + dt_bias)
        )
        beta = torch.sigmoid(b[:, token].float())
        state = state * alpha[:, :, None, None]
        v_delta = (
            v_all[:, token].float() - torch.einsum("bhk,bhvk->bhv", k, state)
        ) * beta[:, :, None]
        state = state + v_delta.unsqueeze(-1) * k.unsqueeze(-2)
        outputs.append(torch.einsum("bhk,bhvk->bhv", q, state))
        checkpoints.append(state.to(torch.bfloat16))
    return (
        torch.stack(outputs, dim=1).to(torch.bfloat16),
        torch.stack(checkpoints, dim=1),
        state.to(torch.bfloat16),
    )


def _load_bf16_serving(
    *,
    batch_size: int,
    seq_len: int,
    num_q_heads: int,
    num_v_heads: int,
    strided_inputs: bool,
    disable_state_update: bool,
    cache_steps: int,
):
    route = cake_gdn.select_cake_gdn_decode_variant(
        arch=_arch(),
        batch_size=batch_size,
        io_dtype="bfloat16",
        state_dtype="bfloat16",
        head_size=_HEAD_SIZE,
        layout="pretranspose",
        num_k_heads=num_q_heads,
        num_q_heads=num_q_heads,
        num_v_heads=num_v_heads,
        scale=_SCALE,
        seq_len=seq_len,
        use_qk_l2norm=True,
        strided_inputs=strided_inputs,
        disable_state_update=disable_state_update,
        cache_intermediate_states=cache_steps > 0,
        cache_steps=cache_steps,
    )
    return route, cake_gdn.load_cake_gdn_kernel(route.variant_name, _arch())


def _launch_bf16_serving(
    entry,
    tensors: dict[str, object],
    *,
    batch_size: int,
    num_q_heads: int,
    num_v_heads: int,
    route_id: str,
) -> None:
    # The grid is ``V / TILE_V`` CTAs per state head; the tile is the selected
    # route's (the T=1 band rule and the MTP rule differ), never re-derived here.
    tile_v = cake_gdn.cake_gdn_bf16_route_tile_v(route_id)
    cache = tensors["intermediate_state"]
    entry(
        tensors["q"],
        tensors["k"],
        tensors["v"],
        tensors["state"],
        tensors["A_log"],
        tensors["a"],
        tensors["dt_bias"],
        tensors["b"],
        tensors["out"],
        cache if cache is not None else tensors["out"],
        tensors["initial_state_indices"],
        tensors["output_state_indices"],
        batch_size * num_v_heads * (_HEAD_SIZE // tile_v),
        1,
        1,
    )


# B 1 / 9: small band (mid4 on sm_107a); 10 / 20 / 21 / 31: the upper small band (the
# TMA-state hqsplit_tma3 body on sm_107a, the small body elsewhere); 32 .. 64: the large
# band (the TMA-state hqsplit_tma3 body on sm_107a, the large body elsewhere).
@pytest.mark.parametrize("batch_size", [1, 9, 10, 20, 21, 31, 32, 34, 35, 37, 64])
def test_exported_decode_matches_torch_on_caller_stream(batch_size: int) -> None:
    tensors = _make_inputs(batch_size)
    initial_state = tensors["state"].clone()
    expected_out, expected_state = _reference(tensors, initial_state)
    route, entry = _load(batch_size)
    band = "small" if batch_size < 32 else "large"
    assert f"nontranspose_{band}" in route.route_id
    assert (
        route.route_id
        == cake_gdn.cake_gdn_nontranspose_fp32_t1_route(batch_size, _arch())[1]
    )

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        _launch(entry, tensors, batch_size)
    stream.synchronize()

    torch.testing.assert_close(
        tensors["out"].float(), expected_out.float(), atol=1e-2, rtol=1e-2
    )
    torch.testing.assert_close(tensors["state"], expected_state, atol=1e-3, rtol=1e-3)


def test_exported_decode_is_cuda_graph_safe() -> None:
    batch_size = 1
    tensors = _make_inputs(batch_size)
    initial_state = tensors["state"].clone()
    expected_out, expected_state = _reference(tensors, initial_state)
    _, entry = _load(batch_size)
    stream = torch.cuda.Stream()

    with torch.cuda.stream(stream):
        _launch(entry, tensors, batch_size)
    stream.synchronize()
    tensors["state"].copy_(initial_state)
    tensors["out"].zero_()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        _launch(entry, tensors, batch_size)
    graph.replay()
    stream.synchronize()

    torch.testing.assert_close(
        tensors["out"].float(), expected_out.float(), atol=1e-2, rtol=1e-2
    )
    torch.testing.assert_close(tensors["state"], expected_state, atol=1e-3, rtol=1e-3)


def _require_tma_state_route(batch_size: int):
    route, entry = _load(batch_size)
    record = cake_gdn._kernel_record(route.variant_name)
    if record["tma_abi"] != "grid_constant":
        pytest.skip(f"{_arch()} runs no TMA-state nontranspose record")
    return route, entry


def test_tma_state_decode_graph_replays_the_state_each_capture_saw() -> None:
    # The TMA-state body takes the state as a by-value tensor map of each call's state: a graph
    # captured on one state tensor replays on that tensor, a second capture on another state
    # tensor replays on its own, and neither replay touches the other tensor.
    batch_size = 64
    _require_tma_state_route(batch_size)
    _, entry = _load(batch_size)
    tensors = _make_inputs(batch_size)
    initial = tensors["state"].clone()
    other = (torch.randn_like(initial) * 0.01).contiguous()
    other_initial = other.clone()
    expected_out, expected_state = _reference(tensors, initial)
    _, expected_other = _reference(tensors, other_initial)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        _launch(entry, tensors, batch_size)
        _launch(entry, tensors, batch_size, state=other)
    stream.synchronize()
    tensors["state"].copy_(initial)
    other.copy_(other_initial)
    first, second = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    with torch.cuda.graph(first, stream=stream):
        _launch(entry, tensors, batch_size)
    with torch.cuda.graph(second, stream=stream):
        _launch(entry, tensors, batch_size, state=other)
    first.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(
        tensors["out"].float(), expected_out.float(), atol=1e-2, rtol=1e-2
    )
    torch.testing.assert_close(tensors["state"], expected_state, atol=1e-3, rtol=1e-3)
    assert torch.equal(other, other_initial)
    after_first = tensors["state"].clone()
    second.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(other, expected_other, atol=1e-3, rtol=1e-3)
    assert torch.equal(tensors["state"], after_first)


@pytest.mark.parametrize("batch_size", [12, 64])
def test_tma_state_decode_tensor_map_follows_the_state_of_each_call(
    batch_size: int,
) -> None:
    # The TMA-state host shim reuses the tensor map it encoded for the same (device,
    # address, B, HV) and encodes a new one otherwise: calls alternating between state
    # tensors, pool slices at other offsets, a state at a freed and reallocated address
    # and a state of one batch less at the same address each update exactly their own
    # state, bit for bit as the same call on a fresh copy, and leave the rest of the pool
    # untouched.
    _require_tma_state_route(batch_size)
    _require_tma_state_route(batch_size - 1)
    _, entry = _load(batch_size)
    _, entry_less = _load(batch_size - 1)
    tensors = _make_inputs(batch_size)
    tensors_less = _make_inputs(batch_size - 1)
    first = tensors["state"]
    initial = first.clone()
    second = (torch.randn_like(first) * 0.01).contiguous()
    pool = (
        torch.randn(
            batch_size + 3, *first.shape[1:], device=first.device, dtype=first.dtype
        )
        * 0.01
    ).contiguous()
    slot_bytes = pool[0].numel() * pool.element_size()

    def check(state: torch.Tensor, inputs: dict[str, torch.Tensor], kernel) -> None:
        rows = state.shape[0]
        pool_before = pool.clone()
        copy = state.clone()
        copy_out = torch.zeros_like(inputs["out"])
        _launch(kernel, {**inputs, "out": copy_out}, rows, state=copy)
        inputs["out"].zero_()
        _launch(kernel, inputs, rows, state=state)
        torch.cuda.synchronize()
        assert torch.equal(state, copy)
        assert torch.equal(inputs["out"], copy_out)
        offset = state.data_ptr() - pool.data_ptr()
        if 0 <= offset < pool.numel() * pool.element_size():
            start = offset // slot_bytes
            assert torch.equal(pool[:start], pool_before[:start])
            assert torch.equal(pool[start + rows :], pool_before[start + rows :])
        else:
            assert torch.equal(pool, pool_before)

    check(first, tensors, entry)
    expected_out, expected_state = _reference(tensors, initial)
    torch.testing.assert_close(
        tensors["out"].float(), expected_out.float(), atol=1e-2, rtol=1e-2
    )
    torch.testing.assert_close(first, expected_state, atol=1e-3, rtol=1e-3)
    for state in (
        second,
        first,
        pool[1 : 1 + batch_size],
        pool[2 : 2 + batch_size],
        second,
        pool[1 : 1 + batch_size],
    ):
        check(state, tensors, entry)
    check(pool[1:batch_size], tensors_less, entry_less)
    check(pool[1 : 1 + batch_size], tensors, entry)
    freed = second.clone()
    check(freed, tensors, entry)
    del freed
    reallocated = (torch.randn_like(second) * 0.01).contiguous()
    check(reallocated, tensors, entry)


def test_tma_state_decode_refuses_a_misaligned_state_before_launch() -> None:
    # The tensor map needs a 16-byte aligned base address: a contiguous state view at a
    # 4-byte offset is refused by the host shim, the state is left untouched and the
    # stream stays usable.
    batch_size = 64
    _require_tma_state_route(batch_size)
    _, entry = _load(batch_size)
    tensors = _make_inputs(batch_size)
    numel = tensors["state"].numel()
    flat = torch.zeros(numel + 4, device=tensors["state"].device, dtype=torch.float32)
    misaligned = flat[1 : 1 + numel].view_as(tensors["state"])
    misaligned.copy_(tensors["state"])
    assert misaligned.is_contiguous() and misaligned.data_ptr() % 16 != 0
    before = misaligned.clone()
    with pytest.raises(ValueError, match="16-byte aligned"):
        _launch(entry, tensors, batch_size, state=misaligned)
    torch.cuda.synchronize()
    assert torch.equal(misaligned, before)
    initial = tensors["state"].clone()
    expected_out, expected_state = _reference(tensors, initial)
    _launch(entry, tensors, batch_size)
    torch.cuda.synchronize()
    torch.testing.assert_close(tensors["state"], expected_state, atol=1e-3, rtol=1e-3)


# B 10 / 21: formerly the mid4_rc_kq128 twin; B 32: formerly the tilev32_x2 twin; B 64:
# formerly the hqsplit twin.
@pytest.mark.parametrize("backend", ["cake_gdn", "auto"])
@pytest.mark.parametrize("batch_size", [10, 21, 32, 64])
def test_public_decode_refuses_a_misaligned_state_and_runs_an_aligned_one_on_tma(
    batch_size: int, backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # No sm_107a record from 10 rows on runs a state whose base is not 16-byte aligned: the
    # pointer twins it replaces move the state with 16-byte vector loads and stores (a
    # misaligned-address fault), and the TMA-state record needs an aligned tensor-map
    # base.  Through the public API the misaligned call is refused before the row
    # resolves its launch, with the state untouched; the same call on an aligned state
    # runs the TMA-state record and matches a direct launch of that record bit for bit.
    # The aligned call resolves the row's launch once (an empty launch table here).
    route, entry = _require_tma_state_route(batch_size)
    tensors = _make_inputs(batch_size)
    initial = tensors["state"].clone()
    numel = initial.numel()
    direct = {"out": tensors["out"].clone(), "state": initial.clone()}
    _launch(entry, {**tensors, "out": direct["out"]}, batch_size, state=direct["state"])
    selected: list[str] = []
    select = cake_gdn.select_cake_gdn_decode_variant

    def spy(**kwargs):
        chosen = select(**kwargs)
        selected.append(chosen.variant_name)
        return chosen

    monkeypatch.setattr(cake_gdn, "select_cake_gdn_decode_variant", spy)
    monkeypatch.setattr(gdn_decode, "_CAKE_GDN_NONTRANSPOSE_LAUNCHES", {})

    def call(state: torch.Tensor) -> None:
        public_nontranspose_decode(
            q=tensors["q"],
            k=tensors["k"],
            v=tensors["v"],
            state=state,
            A_log=tensors["A_log"],
            a=tensors["a"],
            dt_bias=tensors["dt_bias"],
            b=tensors["b"],
            output=tensors["out"],
            backend=backend,
        )

    for offset in (1, 2, 3):
        flat = torch.zeros(numel + 4, device=initial.device, dtype=torch.float32)
        misaligned = flat[offset : offset + numel].view_as(initial)
        misaligned.copy_(initial)
        assert misaligned.is_contiguous() and misaligned.data_ptr() % 16 != 0
        with pytest.raises(ValueError, match="16-byte aligned"):
            call(misaligned)
        torch.cuda.synchronize()
        assert torch.equal(misaligned, initial)
    assert selected == []
    assert gdn_decode._CAKE_GDN_NONTRANSPOSE_LAUNCHES == {}

    tensors["out"].zero_()
    call(tensors["state"])
    torch.cuda.synchronize()
    assert selected == [route.variant_name]
    assert list(gdn_decode._CAKE_GDN_NONTRANSPOSE_LAUNCHES.values()) == [
        (entry, batch_size * 32)
    ]
    assert cake_gdn._kernel_record(route.variant_name)["tma_abi"] == "grid_constant"
    assert torch.equal(tensors["out"], direct["out"])
    assert torch.equal(tensors["state"], direct["state"])
    expected_out, expected_state = _reference(tensors, initial)
    torch.testing.assert_close(
        tensors["out"].float(), expected_out.float(), atol=1e-2, rtol=1e-2
    )
    torch.testing.assert_close(tensors["state"], expected_state, atol=1e-3, rtol=1e-3)


_NONTRANSPOSE_ARGS = ("q", "k", "v", "state", "A_log", "a", "dt_bias", "b", "out")


def _run_nontranspose(tensors: dict[str, torch.Tensor], scale: float = _SCALE):
    return gdn_decode._run_cake_gdn_decode_nontranspose(
        q=tensors["q"],
        k=tensors["k"],
        v=tensors["v"],
        state=tensors["state"],
        A_log=tensors["A_log"],
        a=tensors["a"],
        dt_bias=tensors["dt_bias"],
        b=tensors["b"],
        scale=scale,
        output=tensors["out"],
        use_qk_l2norm=True,
    )


# B 9: small band; 10 / 20: the upper small band from 10 rows (hqsplit_tma3 on sm_107a);
# 21 / 32: the upper small / large band of every architecture.
@pytest.mark.parametrize("batch_size", [9, 10, 20, 21, 32])
def test_public_nontranspose_decode_resolves_each_row_launch_once(
    batch_size: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The public nontranspose decode resolves the route, loads the entry and derives the
    # grid on the first call of a row (device, B, H, HK, HV, scale, l2norm) and reuses
    # them on every later call: each call runs the resolved record bit for bit as a
    # direct launch of it; another scale or batch is another row; a row the resolver
    # refuses is never stored and is refused again.
    route, entry = _load(batch_size)
    calls: list[tuple[str, int, float]] = []
    select = cake_gdn.select_cake_gdn_decode_variant

    def spy(**kwargs):
        chosen = select(**kwargs)
        calls.append(
            (chosen.variant_name, kwargs["batch_size"], float(kwargs["scale"]))
        )
        return chosen

    def refusing_spy(**kwargs):
        calls.append(("refused", kwargs["batch_size"], float(kwargs["scale"])))
        return select(**kwargs)

    tensors = _make_inputs(batch_size)
    initial = tensors["state"].clone()
    direct = {"out": tensors["out"].clone(), "state": initial.clone()}
    _launch(entry, {**tensors, "out": direct["out"]}, batch_size, state=direct["state"])
    blocks_per_state = cake_gdn.cake_gdn_nontranspose_fp32_t1_ctas_per_state(
        route.variant_name
    )
    launches: dict = {}
    monkeypatch.setattr(cake_gdn, "select_cake_gdn_decode_variant", spy)
    monkeypatch.setattr(gdn_decode, "_CAKE_GDN_NONTRANSPOSE_LAUNCHES", launches)
    for _ in range(3):
        tensors["state"].copy_(initial)
        tensors["out"].zero_()
        assert _run_nontranspose(tensors) is tensors["out"]
        torch.cuda.synchronize()
        assert torch.equal(tensors["out"], direct["out"])
        assert torch.equal(tensors["state"], direct["state"])
    assert calls == [(route.variant_name, batch_size, _SCALE)]
    device_index = tensors["q"].get_device()
    assert launches == {
        (device_index, batch_size, 16, 16, 32, _SCALE, True): (
            entry,
            batch_size * 32 * blocks_per_state,
        )
    }
    _run_nontranspose(tensors, scale=1.0)
    _run_nontranspose(tensors, scale=1.0)
    smaller = _make_inputs(batch_size - 1)
    _run_nontranspose(smaller)
    _run_nontranspose(smaller)
    torch.cuda.synchronize()
    assert [call[1:] for call in calls] == [
        (batch_size, _SCALE),
        (batch_size, 1.0),
        (batch_size - 1, _SCALE),
    ]
    assert len(launches) == 3
    monkeypatch.setattr(cake_gdn, "select_cake_gdn_decode_variant", refusing_spy)
    for _ in range(2):
        with pytest.raises(cake_gdn.CakeGDNUnsupportedError):
            _run_nontranspose(tensors, scale=0.5)
    assert calls[3:] == [("refused", batch_size, 0.5)] * 2
    assert len(launches) == 3


def _non_contiguous_copy(tensor: torch.Tensor) -> torch.Tensor:
    wide = torch.zeros(
        *tensor.shape[:-1],
        2 * tensor.shape[-1],
        device=tensor.device,
        dtype=tensor.dtype,
    )
    view = wide[..., ::2]
    view.copy_(tensor)
    assert view.shape == tensor.shape and not view.is_contiguous()
    return view


@pytest.mark.parametrize("name", _NONTRANSPOSE_ARGS)
def test_nontranspose_decode_refuses_each_malformed_tensor_before_launch(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Each tensor of an exact row, on the CPU, of another dtype, twice as wide or
    # non-contiguous, is refused before any launch with the error and message of its
    # check (device, then dtype, then exact contiguous shape); no launch is stored and
    # the state and output are untouched.  The exact row then runs.
    batch_size = 10
    launches: dict = {}
    monkeypatch.setattr(gdn_decode, "_CAKE_GDN_NONTRANSPOSE_LAUNCHES", launches)
    tensors = _make_inputs(batch_size)
    tensors["out"].fill_(3.0)
    state_before = tensors["state"].clone()
    out_before = tensors["out"].clone()
    original = tensors[name]
    other_dtype = {torch.bfloat16: torch.float16, torch.float32: torch.float64}[
        original.dtype
    ]
    cases = (
        (original.cpu(), "requires one CUDA device"),
        (original.to(other_dtype), "requires BF16 I/O/gates and FP32 state/decay"),
        (
            torch.cat([original, original], dim=-1),
            "requires exact contiguous T=1 tensors",
        ),
        (_non_contiguous_copy(original), "requires exact contiguous T=1 tensors"),
    )
    for bad, message in cases:
        with pytest.raises(cake_gdn.CakeGDNUnsupportedError) as error:
            _run_nontranspose({**tensors, name: bad})
        assert str(error.value) == "GDN non-CP nontranspose decode " + message
        torch.cuda.synchronize()
        assert launches == {}
        assert torch.equal(tensors["state"], state_before)
        assert torch.equal(tensors["out"], out_before)
    _run_nontranspose(tensors)
    torch.cuda.synchronize()
    assert len(launches) == 1
    expected_out, expected_state = _reference(tensors, state_before)
    torch.testing.assert_close(
        tensors["out"].float(), expected_out.float(), atol=1e-2, rtol=1e-2
    )
    torch.testing.assert_close(tensors["state"], expected_state, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize(
    (
        "batch_size",
        "seq_len",
        "num_q_heads",
        "num_v_heads",
        "strided_inputs",
        "disable_state_update",
        "cache_steps",
        "pack_gates",
    ),
    [
        (4, 1, 16, 32, True, False, 0, True),
        (4, 1, 4, 8, True, False, 0, False),
        (4, 2, 16, 32, False, True, 4, True),
        (8, 3, 16, 64, True, True, 3, True),
        (8, 4, 16, 64, True, True, 4, True),
        (8, 4, 16, 32, True, True, 4, False),
        (2, 4, 4, 8, True, True, 4, False),
        (3, 4, 4, 8, True, True, 4, False),
        (5, 4, 4, 8, True, True, 4, False),
        (8, 4, 4, 8, True, True, 4, False),
        (8, 2, 16, 64, True, False, 0, True),
        # Qwen3.5 per-rank T=1 serving geometries at SGLang graph batch sizes
        # (one row per grid tile of the state-head rule: 16 / 32 / 64 / 128).
        (1, 1, 16, 32, True, False, 0, False),
        (16, 1, 16, 32, True, False, 0, False),
        (64, 1, 16, 32, True, False, 0, True),
        (2, 1, 8, 16, True, False, 0, False),
        (48, 1, 8, 16, True, False, 0, False),
        (3, 1, 4, 8, True, False, 0, False),
        (8, 1, 8, 32, True, False, 0, False),
        (24, 1, 8, 32, True, False, 0, True),
        (4, 1, 4, 16, True, False, 0, False),
        (128, 1, 4, 16, True, False, 0, False),
        (1, 1, 2, 8, True, False, 0, False),
        (96, 1, 2, 8, True, False, 0, False),
    ],
)
def test_exported_bf16_serving_rows_match_torch_on_caller_stream(
    batch_size: int,
    seq_len: int,
    num_q_heads: int,
    num_v_heads: int,
    strided_inputs: bool,
    disable_state_update: bool,
    cache_steps: int,
    pack_gates: bool,
) -> None:
    tensors = _make_bf16_serving_inputs(
        batch_size=batch_size,
        seq_len=seq_len,
        num_q_heads=num_q_heads,
        num_v_heads=num_v_heads,
        strided_inputs=strided_inputs,
        cache_steps=cache_steps,
        pack_gates=pack_gates,
    )
    expected_out, expected_cache, expected_final = _bf16_serving_reference(tensors)
    backing = tensors["state_backing"]
    output_indices = tensors["output_state_indices"]
    cache = tensors["intermediate_state"]
    assert isinstance(backing, torch.Tensor)
    assert isinstance(output_indices, torch.Tensor)
    backing_before = backing.clone()
    cache_before = cache.clone() if isinstance(cache, torch.Tensor) else None
    route, entry = _load_bf16_serving(
        batch_size=batch_size,
        seq_len=seq_len,
        num_q_heads=num_q_heads,
        num_v_heads=num_v_heads,
        strided_inputs=strided_inputs,
        disable_state_update=disable_state_update,
        cache_steps=cache_steps,
    )
    assert f"t{seq_len}" in route.route_id

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        _launch_bf16_serving(
            entry,
            tensors,
            batch_size=batch_size,
            num_q_heads=num_q_heads,
            num_v_heads=num_v_heads,
            route_id=route.route_id,
        )
    stream.synchronize()

    out = tensors["out"]
    assert isinstance(out, torch.Tensor)
    torch.testing.assert_close(out.float(), expected_out.float(), atol=1e-2, rtol=1e-2)
    if isinstance(cache, torch.Tensor):
        torch.testing.assert_close(
            cache[:, :seq_len].float(),
            expected_cache.float(),
            atol=1e-2,
            rtol=1e-2,
        )
        assert cache_before is not None
        assert torch.equal(cache[:, seq_len:], cache_before[:, seq_len:])
        assert torch.equal(backing, backing_before)
    else:
        state = tensors["state"]
        assert isinstance(state, torch.Tensor)
        torch.testing.assert_close(
            state.index_select(0, output_indices.long()).float(),
            expected_final.float(),
            atol=1e-2,
            rtol=1e-2,
        )
        assert torch.equal(backing[:, num_v_heads:], backing_before[:, num_v_heads:])


@pytest.mark.parametrize(
    ("batch_size", "num_q_heads", "num_v_heads", "pack_gates", "seq_len"),
    [
        (8, 16, 64, True, 4),
        (8, 16, 32, False, 4),
        (2, 4, 8, False, 4),
        (3, 4, 8, False, 4),
        (5, 4, 8, False, 4),
        (8, 4, 8, False, 4),
        # Qwen3.5-35B-A3B TP=2 verify windows (tile16 records specialized to T=7 / T=8)
        (1, 8, 16, False, 7),
        (4, 8, 16, False, 7),
        (1, 8, 16, False, 8),
        # wide rows (TILE_V_WIDE 32 / 64; the `wide128_vpre` records on sm_107a)
        (5, 8, 16, False, 7),
        (8, 16, 64, True, 3),
    ],
)
def test_exported_bf16_verify_is_cuda_graph_safe(
    batch_size: int,
    num_q_heads: int,
    num_v_heads: int,
    pack_gates: bool,
    seq_len: int,
) -> None:
    cache_steps = seq_len
    tensors = _make_bf16_serving_inputs(
        batch_size=batch_size,
        seq_len=seq_len,
        num_q_heads=num_q_heads,
        num_v_heads=num_v_heads,
        strided_inputs=True,
        cache_steps=cache_steps,
        pack_gates=pack_gates,
    )
    expected_out, expected_cache, _ = _bf16_serving_reference(tensors)
    backing = tensors["state_backing"]
    out = tensors["out"]
    cache = tensors["intermediate_state"]
    assert isinstance(backing, torch.Tensor)
    assert isinstance(out, torch.Tensor)
    assert isinstance(cache, torch.Tensor)
    backing_before = backing.clone()
    route, entry = _load_bf16_serving(
        batch_size=batch_size,
        seq_len=seq_len,
        num_q_heads=num_q_heads,
        num_v_heads=num_v_heads,
        strided_inputs=True,
        disable_state_update=True,
        cache_steps=cache_steps,
    )
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        _launch_bf16_serving(
            entry,
            tensors,
            batch_size=batch_size,
            num_q_heads=num_q_heads,
            num_v_heads=num_v_heads,
            route_id=route.route_id,
        )
    stream.synchronize()
    eager_out = out.clone()
    eager_cache = cache.clone()
    out.zero_()
    cache.fill_(3.25)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        _launch_bf16_serving(
            entry,
            tensors,
            batch_size=batch_size,
            num_q_heads=num_q_heads,
            num_v_heads=num_v_heads,
            route_id=route.route_id,
        )
    graph.replay()
    stream.synchronize()

    torch.testing.assert_close(out.float(), expected_out.float(), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(
        cache.float(), expected_cache.float(), atol=1e-2, rtol=1e-2
    )
    assert torch.equal(out, eager_out)
    assert torch.equal(cache, eager_cache)
    assert torch.equal(backing, backing_before)


def test_exported_prefill_matches_torch_and_is_cuda_graph_safe() -> None:
    tensors = _make_prefill_inputs()
    expected = _prefill_reference(tensors)
    route, entry = _load_prefill()
    assert route.route_id == "flashinfer.gdn_prefill.noncp.single_chunk.dvsplit"
    stream = torch.cuda.Stream()

    with torch.cuda.stream(stream):
        _launch_prefill(entry, tensors)
    stream.synchronize()
    torch.testing.assert_close(
        tensors["out"].float(), expected.float(), atol=1e-2, rtol=1e-2
    )
    eager = tensors["out"].clone()
    tensors["out"].zero_()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        _launch_prefill(entry, tensors)
    graph.replay()
    stream.synchronize()

    torch.testing.assert_close(
        tensors["out"].float(), expected.float(), atol=1e-2, rtol=1e-2
    )
    assert torch.equal(tensors["out"], eager)


@pytest.mark.parametrize(
    "batch_size,seq_len,num_q_heads,num_v_heads,strided_inputs,disable_state_update,cache_steps,pack_gates",
    [
        (4, 1, 16, 32, True, False, 0, True),
        (4, 2, 16, 32, False, True, 4, True),
        (8, 3, 16, 64, True, True, 3, True),
        (8, 4, 16, 64, True, True, 4, True),
        (8, 2, 16, 64, True, False, 0, True),
        (8, 4, 16, 32, True, True, 4, False),
        (4, 1, 4, 8, True, False, 0, False),
        (1, 4, 4, 8, True, True, 4, False),
        (2, 4, 4, 8, True, True, 4, False),
        (3, 4, 4, 8, True, True, 4, False),
        (4, 4, 4, 8, True, True, 4, False),
        (5, 4, 4, 8, True, True, 4, False),
        (6, 4, 4, 8, True, True, 4, False),
        (7, 4, 4, 8, True, True, 4, False),
        (8, 4, 4, 8, True, True, 4, False),
        (5, 4, 4, 8, False, True, 4, False),
    ],
)
def test_public_cake_gdn_bf16_rows_match_independent_recurrence_on_caller_stream(
    batch_size,
    seq_len,
    num_q_heads,
    num_v_heads,
    strided_inputs,
    disable_state_update,
    cache_steps,
    pack_gates,
):
    tensors = _make_bf16_serving_inputs(
        batch_size=batch_size,
        seq_len=seq_len,
        num_q_heads=num_q_heads,
        num_v_heads=num_v_heads,
        strided_inputs=strided_inputs,
        cache_steps=cache_steps,
        pack_gates=pack_gates,
    )
    expected_out, expected_cache, expected_final = _bf16_serving_reference(tensors)
    state = tensors["state"]
    backing = tensors["state_backing"]
    out = tensors["out"]
    cache = tensors["intermediate_state"]
    initial_indices = tensors["initial_state_indices"]
    output_indices = tensors["output_state_indices"]
    assert isinstance(state, torch.Tensor)
    assert isinstance(backing, torch.Tensor)
    assert isinstance(out, torch.Tensor)
    assert isinstance(initial_indices, torch.Tensor)
    assert isinstance(output_indices, torch.Tensor)
    backing_before = backing.clone()

    def launch():
        return public_pretranspose_decode(
            q=tensors["q"],
            k=tensors["k"],
            v=tensors["v"],
            state=None,
            A_log=tensors["A_log"],
            a=tensors["a"],
            dt_bias=tensors["dt_bias"],
            b=tensors["b"],
            output=out,
            use_qk_l2norm=True,
            initial_state=state,
            initial_state_indices=initial_indices,
            output_state_indices=output_indices,
            intermediate_states_buffer=cache,
            disable_state_update=disable_state_update,
            backend="cake_gdn",
        )

    stream = torch.cuda.Stream(device=tensors["q"].device)
    original_device = torch.cuda.current_device()
    target_device = int(tensors["q"].device.index or 0)
    if torch.cuda.device_count() < 2:
        with torch.cuda.stream(stream):
            returned_out, returned_state = launch()
    else:
        other_device = (target_device + 1) % torch.cuda.device_count()
        with torch.cuda.device(target_device):
            previous_target_stream = torch.cuda.current_stream(target_device)
            torch.cuda.set_stream(stream)
        torch.cuda.set_device(other_device)
        try:
            returned_out, returned_state = launch()
            assert torch.cuda.current_device() == other_device
        finally:
            with torch.cuda.device(target_device):
                torch.cuda.set_stream(previous_target_stream)
            torch.cuda.set_device(original_device)
    stream.synchronize()
    assert returned_out is out
    assert returned_state is state
    torch.testing.assert_close(out.float(), expected_out.float(), atol=1e-2, rtol=1e-2)
    if isinstance(cache, torch.Tensor):
        torch.testing.assert_close(
            cache[:, :seq_len].float(), expected_cache.float(), atol=1e-2, rtol=1e-2
        )
        assert torch.equal(backing, backing_before)
    else:
        torch.testing.assert_close(
            state.index_select(0, output_indices.long()).float(),
            expected_final.float(),
            atol=1e-2,
            rtol=1e-2,
        )


def test_public_bf16_cache_call_with_state_update_writes_the_pool():
    # B=8, T=4, H=16, HV=64 with a five-step cache and disable_state_update=False:
    # the pool gets the final state, as without the cache.  The Cake export ships its
    # BF16 cache rows only without the update, so backend="cake_gdn" refuses the call
    # before any launch and backend="auto" runs the FlashInfer kernel.
    seq_len, num_v_heads = 4, 64
    tensors = _make_bf16_serving_inputs(
        batch_size=8,
        seq_len=seq_len,
        num_q_heads=16,
        num_v_heads=num_v_heads,
        strided_inputs=True,
        cache_steps=5,
    )
    expected_out, expected_cache, expected_final = _bf16_serving_reference(tensors)
    state = tensors["state"]
    backing = tensors["state_backing"]
    out = tensors["out"]
    cache = tensors["intermediate_state"]
    write_indices = tensors["output_state_indices"]
    assert isinstance(state, torch.Tensor)
    assert isinstance(backing, torch.Tensor)
    assert isinstance(out, torch.Tensor)
    assert isinstance(cache, torch.Tensor)
    assert isinstance(write_indices, torch.Tensor)
    backing_before = backing.clone()
    cache_before = cache.clone()

    def call(backend):
        return public_pretranspose_decode(
            q=tensors["q"],
            k=tensors["k"],
            v=tensors["v"],
            state=None,
            A_log=tensors["A_log"],
            a=tensors["a"],
            dt_bias=tensors["dt_bias"],
            b=tensors["b"],
            output=out,
            use_qk_l2norm=True,
            initial_state=state,
            initial_state_indices=tensors["initial_state_indices"],
            output_state_indices=write_indices,
            intermediate_states_buffer=cache,
            disable_state_update=False,
            backend=backend,
        )

    with pytest.raises(cake_gdn.CakeGDNUnsupportedError):
        call("cake_gdn")
    torch.cuda.synchronize()
    assert torch.equal(backing, backing_before)
    assert torch.equal(cache, cache_before)

    returned_out, returned_state = call("auto")
    torch.cuda.synchronize()
    assert returned_out is out
    assert returned_state is state
    torch.testing.assert_close(out.float(), expected_out.float(), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(
        cache[:, :seq_len].float(), expected_cache.float(), atol=1e-2, rtol=1e-2
    )
    assert torch.equal(cache[:, seq_len:], cache_before[:, seq_len:])
    written = state.index_select(0, write_indices.long())
    torch.testing.assert_close(
        written.float(), expected_final.float(), atol=1e-2, rtol=1e-2
    )
    assert torch.equal(written, cache[:, seq_len - 1])
    # Only the write slots' state heads change (not the read slots, the other slots
    # or the padding head of each slot).
    touched = torch.zeros(backing.shape[0], dtype=torch.bool, device=backing.device)
    touched[write_indices.long()] = True
    assert torch.equal(backing[~touched], backing_before[~touched])
    assert torch.equal(
        backing[touched][:, num_v_heads:], backing_before[touched][:, num_v_heads:]
    )


@pytest.mark.parametrize(
    "batch_size,num_q_heads,num_v_heads,pack_gates",
    ((4, 4, 8, False), (8, 16, 64, True)),
)
def test_public_cake_gdn_bf16_verify_is_cuda_graph_safe(
    batch_size, num_q_heads, num_v_heads, pack_gates
):
    tensors = _make_bf16_serving_inputs(
        batch_size=batch_size,
        seq_len=4,
        num_q_heads=num_q_heads,
        num_v_heads=num_v_heads,
        strided_inputs=True,
        cache_steps=4,
        pack_gates=pack_gates,
    )
    expected_out, expected_cache, _ = _bf16_serving_reference(tensors)
    state = tensors["state"]
    out = tensors["out"]
    cache = tensors["intermediate_state"]
    initial_indices = tensors["initial_state_indices"]
    output_indices = tensors["output_state_indices"]
    assert isinstance(state, torch.Tensor)
    assert isinstance(out, torch.Tensor)
    assert isinstance(cache, torch.Tensor)
    assert isinstance(initial_indices, torch.Tensor)
    assert isinstance(output_indices, torch.Tensor)

    def launch():
        public_pretranspose_decode(
            q=tensors["q"],
            k=tensors["k"],
            v=tensors["v"],
            state=None,
            A_log=tensors["A_log"],
            a=tensors["a"],
            dt_bias=tensors["dt_bias"],
            b=tensors["b"],
            output=out,
            initial_state=state,
            initial_state_indices=initial_indices,
            output_state_indices=output_indices,
            intermediate_states_buffer=cache,
            disable_state_update=True,
            backend="cake_gdn",
        )

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        launch()
    stream.synchronize()
    eager_out, eager_cache = out.clone(), cache.clone()
    out.zero_()
    cache.fill_(3.25)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        launch()
    graph.replay()
    stream.synchronize()
    torch.testing.assert_close(out.float(), expected_out.float(), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(
        cache.float(), expected_cache.float(), atol=1e-2, rtol=1e-2
    )
    assert torch.equal(out, eager_out)
    assert torch.equal(cache, eager_cache)


@pytest.mark.parametrize("batch_size", (1, 32))
def test_public_cake_gdn_fp32_t1_pretranspose_matches_independent_recurrence(
    batch_size,
):
    tensors = _make_fp32_mtp_inputs(batch_size=batch_size, seq_len=1)
    for name in ("q", "k", "v", "a", "b", "state"):
        tensors[name] = tensors[name].contiguous()
    expected_out, _, expected_final = _fp32_mtp_reference(tensors)
    out, state = public_pretranspose_decode(
        q=tensors["q"],
        k=tensors["k"],
        v=tensors["v"],
        state=None,
        A_log=tensors["A_log"],
        a=tensors["a"],
        dt_bias=tensors["dt_bias"],
        b=tensors["b"],
        output=tensors["out"],
        initial_state=tensors["state"],
        initial_state_indices=tensors["initial_state_indices"],
        output_state_indices=tensors["output_state_indices"],
        backend="cake_gdn",
    )
    active = torch.where(tensors["initial_state_indices"] >= 0)[0]
    torch.testing.assert_close(
        out.index_select(0, active).float(),
        expected_out.index_select(0, active).float(),
        atol=1e-2,
        rtol=1e-2,
    )
    torch.testing.assert_close(
        state.index_select(
            0, tensors["output_state_indices"].index_select(0, active).long()
        ),
        expected_final.index_select(0, active),
        atol=1e-3,
        rtol=1e-3,
    )


@pytest.mark.parametrize("batch_size,seq_len", ((1, 2), (4, 4), (16, 4), (64, 4)))
def test_public_cake_gdn_fp32_mtp_rows_match_independent_recurrence_on_caller_stream(
    batch_size, seq_len
):
    tensors = _make_fp32_mtp_inputs(batch_size=batch_size, seq_len=seq_len)
    expected = _fp32_mtp_reference(tensors)
    backing_before = tensors["state_backing"].clone()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        returned_out, returned_state = public_pretranspose_decode(
            q=tensors["q"],
            k=tensors["k"],
            v=tensors["v"],
            state=None,
            A_log=tensors["A_log"],
            a=tensors["a"],
            dt_bias=tensors["dt_bias"],
            b=tensors["b"],
            output=tensors["out"],
            initial_state=tensors["state"],
            initial_state_indices=tensors["initial_state_indices"],
            output_state_indices=tensors["output_state_indices"],
            intermediate_states_buffer=tensors["intermediate_state"],
            disable_state_update=seq_len == 2,
            backend="cake_gdn",
        )
    stream.synchronize()
    assert returned_out is tensors["out"]
    assert returned_state is tensors["state"]
    _assert_fp32_mtp_result(
        tensors,
        expected,
        disable_state_update=seq_len == 2,
        backing_before=backing_before,
    )


def test_public_cake_gdn_fp32_mtp_verify_is_cuda_graph_safe():
    tensors = _make_fp32_mtp_inputs(batch_size=1, seq_len=2)
    expected = _fp32_mtp_reference(tensors)
    backing_before = tensors["state_backing"].clone()

    def launch():
        public_pretranspose_decode(
            q=tensors["q"],
            k=tensors["k"],
            v=tensors["v"],
            state=None,
            A_log=tensors["A_log"],
            a=tensors["a"],
            dt_bias=tensors["dt_bias"],
            b=tensors["b"],
            output=tensors["out"],
            initial_state=tensors["state"],
            initial_state_indices=tensors["initial_state_indices"],
            output_state_indices=tensors["output_state_indices"],
            intermediate_states_buffer=tensors["intermediate_state"],
            disable_state_update=True,
            backend="cake_gdn",
        )

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        launch()
    stream.synchronize()
    tensors["out"].fill_(7.5)
    tensors["intermediate_state"].fill_(3.25)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        launch()
    graph.replay()
    stream.synchronize()
    _assert_fp32_mtp_result(
        tensors,
        expected,
        disable_state_update=True,
        backing_before=backing_before,
    )


@pytest.mark.parametrize("batch_size", (1, 24, 32))
def test_public_cake_gdn_fp32_nontranspose_t1_matches_independent_recurrence_on_stream(
    batch_size,
):
    tensors = _make_inputs(batch_size)
    initial_state = tensors["state"].clone()
    expected_out, expected_state = _reference(tensors, initial_state)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        out, state = public_nontranspose_decode(
            q=tensors["q"],
            k=tensors["k"],
            v=tensors["v"],
            state=tensors["state"],
            A_log=tensors["A_log"],
            a=tensors["a"],
            dt_bias=tensors["dt_bias"],
            b=tensors["b"],
            output=tensors["out"],
            backend="cake_gdn",
        )
    stream.synchronize()
    assert out is tensors["out"]
    assert state is tensors["state"]
    torch.testing.assert_close(out.float(), expected_out.float(), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(state, expected_state, atol=1e-3, rtol=1e-3)


def test_public_cake_gdn_fp32_nontranspose_t1_is_cuda_graph_safe():
    tensors = _make_inputs(1)
    initial_state = tensors["state"].clone()
    expected_out, expected_state = _reference(tensors, initial_state)

    def launch():
        public_nontranspose_decode(
            q=tensors["q"],
            k=tensors["k"],
            v=tensors["v"],
            state=tensors["state"],
            A_log=tensors["A_log"],
            a=tensors["a"],
            dt_bias=tensors["dt_bias"],
            b=tensors["b"],
            output=tensors["out"],
            backend="cake_gdn",
        )

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        launch()
    stream.synchronize()
    tensors["state"].copy_(initial_state)
    tensors["out"].zero_()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        launch()
    graph.replay()
    stream.synchronize()
    torch.testing.assert_close(
        tensors["out"].float(), expected_out.float(), atol=1e-2, rtol=1e-2
    )
    torch.testing.assert_close(tensors["state"], expected_state, atol=1e-3, rtol=1e-3)


def _make_public_fp32_t1_validation_inputs():
    tensors = _make_fp32_mtp_inputs(batch_size=1, seq_len=1)
    for name in ("q", "k", "v", "a", "b", "state"):
        tensors[name] = tensors[name].contiguous()
    return tensors


def _call_public_fp32_t1_validation(tensors):
    return public_pretranspose_decode(
        q=tensors["q"],
        k=tensors["k"],
        v=tensors["v"],
        state=None,
        A_log=tensors["A_log"],
        a=tensors["a"],
        dt_bias=tensors["dt_bias"],
        b=tensors["b"],
        output=tensors["out"],
        initial_state=tensors["state"],
        initial_state_indices=tensors["initial_state_indices"],
        output_state_indices=tensors["output_state_indices"],
        backend="cake_gdn",
    )


@pytest.mark.parametrize(
    "index_name", ("initial_state_indices", "output_state_indices")
)
def test_public_cake_gdn_decode_rejects_cpu_state_indices_before_launch(index_name):
    tensors = _make_public_fp32_t1_validation_inputs()
    tensors[index_name] = tensors[index_name].cpu()
    stream = torch.cuda.Stream()
    with (
        pytest.raises(
            cake_gdn.CakeGDNUnsupportedError,
            match="all tensors on one CUDA device|output state indices on the input CUDA device",
        ),
        torch.cuda.stream(stream),
    ):
        _call_public_fp32_t1_validation(tensors)


@pytest.mark.parametrize(
    "index_name", ("initial_state_indices", "output_state_indices")
)
def test_public_cake_gdn_decode_rejects_mismatched_cuda_device_before_launch(
    index_name,
):
    if torch.cuda.device_count() < 2:
        pytest.skip("mixed-device rejection requires two visible CUDA devices")
    tensors = _make_public_fp32_t1_validation_inputs()
    current = tensors["q"].device.index or 0
    other = (current + 1) % torch.cuda.device_count()
    tensors[index_name] = tensors[index_name].to(torch.device("cuda", other))
    stream = torch.cuda.Stream(device=tensors["q"].device)
    with (
        pytest.raises(
            cake_gdn.CakeGDNUnsupportedError,
            match="all tensors on one CUDA device|output state indices on the input CUDA device",
        ),
        torch.cuda.stream(stream),
    ):
        _call_public_fp32_t1_validation(tensors)


# (state dtype, B, T, H, HV, disable_state_update, checkpoint steps)
_PRETRANSPOSE_ALIGNMENT_ROWS = [
    # BF16 T=1: vec8 t16 / vec8occ t64 / wide128 (vec8occ t16 / vec8 t32 / vec8occ t32
    # on sm_107a; vec8r56 t16 on sm_103a).
    ("bf16", 4, 1, 16, 32, False, 0),
    ("bf16", 16, 1, 16, 32, False, 0),
    ("bf16", 32, 1, 16, 32, False, 0),
    # BF16 verify on the tile16 body, BF16 checkpoint on the wide body.
    ("bf16", 4, 4, 4, 8, True, 4),
    ("bf16", 8, 4, 16, 64, False, 5),
    # FP32 T=1: splitv8 (splitv8 / reg_ost / tilev32 / tilev32_ord_outlate_ld_grp on
    # sm_107a).
    ("fp32", 1, 1, 16, 32, False, 0),
    ("fp32", 4, 1, 16, 32, False, 0),
    ("fp32", 16, 1, 16, 32, False, 0),
    ("fp32", 64, 1, 16, 32, False, 0),
    # FP32 MTP verify and update rows.
    ("fp32", 1, 2, 16, 32, True, 2),
    ("fp32", 4, 4, 16, 32, False, 4),
    ("fp32", 16, 4, 16, 32, False, 4),
]
# The FlashInfer kernels the public pretranspose decode can fall back to.
_PRETRANSPOSE_FALLBACKS = (
    "_gated_delta_rule_bf16_state",
    "_gated_delta_rule_bf16_state_mtp",
    "_gated_delta_rule_t1_rubin",
    "gated_delta_rule_mtp",
    "run_pretranspose_decode",
)


def _pretranspose_alignment_route(
    state_dtype, batch_size, seq_len, num_q_heads, num_v_heads, disable, cache_steps
):
    # BF16 and FP32 MTP rows take fused-QKV views; FP32 T=1 rows contiguous tensors.
    try:
        return cake_gdn.select_cake_gdn_decode_variant(
            arch=_arch(),
            batch_size=batch_size,
            io_dtype="bfloat16",
            state_dtype="bfloat16" if state_dtype == "bf16" else "float32",
            head_size=_HEAD_SIZE,
            layout="pretranspose",
            num_k_heads=num_q_heads,
            num_q_heads=num_q_heads,
            num_v_heads=num_v_heads,
            scale=_SCALE,
            seq_len=seq_len,
            use_qk_l2norm=True,
            strided_inputs=state_dtype == "bf16" or seq_len > 1,
            disable_state_update=disable,
            cache_intermediate_states=cache_steps > 0,
            cache_steps=cache_steps,
        )
    except cake_gdn.CakeGDNUnsupportedError as error:
        pytest.skip(f"no Cake pretranspose route for this row: {error}")


def _make_pretranspose_alignment_inputs(
    state_dtype, batch_size, seq_len, num_q_heads, num_v_heads, cache_steps
) -> dict:
    if state_dtype == "bf16":
        return _make_bf16_serving_inputs(
            batch_size=batch_size,
            seq_len=seq_len,
            num_q_heads=num_q_heads,
            num_v_heads=num_v_heads,
            strided_inputs=True,
            cache_steps=cache_steps,
        )
    tensors = _make_fp32_mtp_inputs(batch_size=batch_size, seq_len=seq_len)
    if seq_len == 1:
        for name in ("q", "k", "v", "a", "b", "state"):
            tensors[name] = tensors[name].contiguous()
        tensors["intermediate_state"] = None
    return tensors


def _call_public_pretranspose(
    tensors: dict, *, backend: str, disable_state_update: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    return public_pretranspose_decode(
        q=tensors["q"],
        k=tensors["k"],
        v=tensors["v"],
        state=None,
        A_log=tensors["A_log"],
        a=tensors["a"],
        dt_bias=tensors["dt_bias"],
        b=tensors["b"],
        output=tensors["out"],
        use_qk_l2norm=True,
        initial_state=tensors["state"],
        initial_state_indices=tensors["initial_state_indices"],
        output_state_indices=tensors["output_state_indices"],
        intermediate_states_buffer=tensors["intermediate_state"],
        disable_state_update=disable_state_update,
        backend=backend,
    )


def _misaligned_copy(tensor: torch.Tensor, offset_bytes: int) -> torch.Tensor:
    # A contiguous copy of ``tensor`` whose base is ``offset_bytes`` past a 16-byte
    # aligned address.
    offset = offset_bytes // tensor.element_size()
    numel = tensor.numel()
    flat = torch.empty(numel + offset, device=tensor.device, dtype=tensor.dtype)
    view = flat[offset : offset + numel].view_as(tensor)
    view.copy_(tensor)
    assert view.is_contiguous() and view.data_ptr() % 16 == offset_bytes
    return view


@pytest.mark.parametrize("backend", ["cake_gdn", "auto"])
@pytest.mark.parametrize(
    "state_dtype,batch_size,seq_len,num_q_heads,num_v_heads,disable_state_update,cache_steps",
    _PRETRANSPOSE_ALIGNMENT_ROWS,
)
def test_public_pretranspose_decode_refuses_misaligned_views_before_launch(
    state_dtype,
    batch_size,
    seq_len,
    num_q_heads,
    num_v_heads,
    disable_state_update,
    cache_steps,
    backend,
    monkeypatch,
):
    # Contiguous views at an unaligned storage offset: the Cake pretranspose kernels
    # read q and k in up to 16-byte vectors (8-byte with an FP32 state), v and the
    # output in 8-byte vectors and move the state and the checkpoint in up to 16-byte
    # copies, so such a view would fault asynchronously.  Through the public API it is
    # refused before the row resolves, under backend="auto" as under "cake_gdn" (no
    # fallback either), with the state, the output and the checkpoint untouched; the
    # same call on the aligned tensors then runs the row's record and matches the
    # reference recurrence.
    route = _pretranspose_alignment_route(
        state_dtype,
        batch_size,
        seq_len,
        num_q_heads,
        num_v_heads,
        disable_state_update,
        cache_steps,
    )
    tensors = _make_pretranspose_alignment_inputs(
        state_dtype, batch_size, seq_len, num_q_heads, num_v_heads, cache_steps
    )
    if state_dtype == "bf16":
        expected = _bf16_serving_reference(tensors)
    else:
        expected = _fp32_mtp_reference(tensors)
    written = [
        name
        for name in ("state", "out", "intermediate_state")
        if tensors[name] is not None
    ]
    before = {name: tensors[name].clone() for name in written}
    backing_before = tensors["state_backing"].clone() if seq_len > 1 else None
    selected: list[str] = []
    select = cake_gdn.select_cake_gdn_decode_variant

    def spy(**kwargs):
        chosen = select(**kwargs)
        selected.append(chosen.variant_name)
        return chosen

    def fell_back(*args, **kwargs):
        raise AssertionError("fell back to a FlashInfer kernel")

    monkeypatch.setattr(cake_gdn, "select_cake_gdn_decode_variant", spy)
    for name in _PRETRANSPOSE_FALLBACKS:
        monkeypatch.setattr(gdn_decode, name, fell_back)

    cases = [
        ("q", 8 if state_dtype == "bf16" else 4),
        ("k", 2),
        ("v", 4),
        ("out", 2),
        ("state", 8),
    ]
    if cache_steps:
        cases.append(("intermediate_state", 8))
    for name, offset in cases:
        misaligned = _misaligned_copy(tensors[name], offset)
        with pytest.raises(ValueError, match="aligned"):
            _call_public_pretranspose(
                {**tensors, name: misaligned},
                backend=backend,
                disable_state_update=disable_state_update,
            )
        torch.cuda.synchronize()
        for written_name in written:
            assert torch.equal(tensors[written_name], before[written_name])
        if name in before:
            assert torch.equal(misaligned, before[name])
    assert selected == []

    returned_out, returned_state = _call_public_pretranspose(
        tensors, backend=backend, disable_state_update=disable_state_update
    )
    torch.cuda.synchronize()
    assert selected == [route.variant_name]
    assert returned_out is tensors["out"]
    assert returned_state is tensors["state"]
    out, state, cache = tensors["out"], tensors["state"], tensors["intermediate_state"]
    if state_dtype == "bf16":
        expected_out, expected_cache, expected_final = expected
        torch.testing.assert_close(
            out.float(), expected_out.float(), atol=1e-2, rtol=1e-2
        )
        if cache_steps:
            torch.testing.assert_close(
                cache[:, :seq_len].float(), expected_cache.float(), atol=1e-2, rtol=1e-2
            )
            assert torch.equal(tensors["state_backing"], backing_before)
        else:
            write_indices = tensors["output_state_indices"].long()
            torch.testing.assert_close(
                state.index_select(0, write_indices).float(),
                expected_final.float(),
                atol=1e-2,
                rtol=1e-2,
            )
    elif seq_len == 1:
        expected_out, _, expected_final = expected
        active = torch.where(tensors["initial_state_indices"] >= 0)[0]
        torch.testing.assert_close(
            out.index_select(0, active).float(),
            expected_out.index_select(0, active).float(),
            atol=1e-2,
            rtol=1e-2,
        )
        write_indices = tensors["output_state_indices"].index_select(0, active).long()
        torch.testing.assert_close(
            state.index_select(0, write_indices),
            expected_final.index_select(0, active),
            atol=1e-3,
            rtol=1e-3,
        )
    else:
        _assert_fp32_mtp_result(
            tensors,
            expected,
            disable_state_update=disable_state_update,
            backing_before=backing_before,
        )


# One view per case whose strides break the Cake kernels' vector alignment:
# (state dtype, B, T, H, HV, disable_state_update, checkpoint steps, tensor, padded
# dimension).  The stride of the padded dimension sits half a vector past a whole
# number of vectors: q and k rows 132 elements (264 bytes) apart with a BF16 state, v
# rows and FP32-state q and k rows 130 elements (260 bytes) apart, and pool slots or
# FP32 heads 8 bytes past a whole number of 16-byte vectors.  Under backend="auto" the
# cases reach each FlashInfer kernel such a view can fall back to: the BF16 T=1 kernels
# (from B * HV = 512 the wide one; on sm_107a the Rubin kernel for the v view and the
# wide one for the pool, whose slot stride the Rubin kernel cannot be built for), the
# BF16 MTP kernels and the FP32 MTP kernel.
_STRIDE_FALLBACK_CASES = {
    "bf16_t1_q": ("bf16", 4, 1, 16, 32, False, 0, "q", 2),
    "bf16_t1_k": ("bf16", 4, 1, 16, 32, False, 0, "k", 2),
    "bf16_t1_v": ("bf16", 4, 1, 16, 32, False, 0, "v", 2),
    "bf16_t1_state": ("bf16", 4, 1, 16, 32, False, 0, "state", 0),
    "bf16_t1_wide_v": ("bf16", 16, 1, 16, 32, False, 0, "v", 2),
    "bf16_t1_wide_state": ("bf16", 16, 1, 16, 32, False, 0, "state", 0),
    "bf16_verify_v": ("bf16", 4, 4, 4, 8, True, 4, "v", 2),
    "bf16_checkpoint_q": ("bf16", 8, 4, 16, 64, False, 5, "q", 2),
    "bf16_checkpoint_k": ("bf16", 8, 4, 16, 64, False, 5, "k", 2),
    "bf16_checkpoint_state": ("bf16", 8, 4, 16, 64, False, 5, "state", 0),
    "fp32_mtp_q": ("fp32", 4, 4, 16, 32, False, 4, "q", 2),
    "fp32_mtp_k": ("fp32", 4, 4, 16, 32, False, 4, "k", 2),
    "fp32_mtp_v": ("fp32", 4, 4, 16, 32, False, 4, "v", 2),
    "fp32_mtp_state_head": ("fp32", 4, 4, 16, 32, False, 4, "state", 1),
    "fp32_mtp_state_slot": ("fp32", 4, 4, 16, 32, False, 4, "state", 0),
}
_STRIDE_FALLBACK_OK = "cake-gdn-stride-fallback: bitwise equal"


def _alignment_breaking_copy(
    tensor: torch.Tensor, name: str, state_dtype: str, padded_dim: int
) -> torch.Tensor:
    # A copy of ``tensor`` whose stride of ``padded_dim`` is half a vector longer than
    # packed: the vectors of q and k are 16 bytes with a BF16 state (8 with an FP32
    # state), those of v 8 bytes and those of the state 16 bytes.
    align = 16 if name == "state" or (state_dtype == "bf16" and name != "v") else 8
    packed = tensor.shape[padded_dim + 1 :].numel()
    backing = torch.empty(
        *tensor.shape[: padded_dim + 1],
        packed + align // 2 // tensor.element_size(),
        device=tensor.device,
        dtype=tensor.dtype,
    )
    view = backing[..., :packed].view(tensor.shape)
    view.copy_(tensor)
    assert not gdn_decode._cake_gdn_strides_keep_alignment(view, align)
    return view


def _same_layout_copy(tensor: torch.Tensor) -> torch.Tensor:
    copy = torch.empty_strided(
        tensor.shape, tensor.stride(), device=tensor.device, dtype=tensor.dtype
    )
    copy.copy_(tensor)
    return copy


def _run_pretranspose_stride_fallback_child(case_name: str) -> None:
    (
        state_dtype,
        batch_size,
        seq_len,
        num_q_heads,
        num_v_heads,
        disable_state_update,
        cache_steps,
        name,
        padded_dim,
    ) = _STRIDE_FALLBACK_CASES[case_name]
    tensors = _make_pretranspose_alignment_inputs(
        state_dtype, batch_size, seq_len, num_q_heads, num_v_heads, cache_steps
    )
    if state_dtype == "fp32":
        # A packed pool and distinct live slots: the case's view is the only layout
        # that differs from a plain call, and the comparison covers every batch row.
        tensors["state"] = tensors["state"].contiguous()
        device = tensors["q"].device
        tensors["initial_state_indices"] = torch.arange(
            1, 2 * batch_size, 2, device=device, dtype=torch.int32
        )
        tensors["output_state_indices"] = tensors["initial_state_indices"] + 1
    view = _alignment_breaking_copy(tensors[name], name, state_dtype, padded_dim)
    selected: list[str] = []
    select = cake_gdn.select_cake_gdn_decode_variant

    def spy(**kwargs):
        chosen = select(**kwargs)
        selected.append(chosen.variant_name)
        return chosen

    cake_gdn.select_cake_gdn_decode_variant = spy

    def run(backend: str, target: torch.Tensor) -> dict:
        # Fresh copies of the written tensors, in the layout of the call's tensors.
        values = {**tensors, name: target}
        for written in ("out", "state", "intermediate_state"):
            if values[written] is not None:
                values[written] = _same_layout_copy(values[written])
        values["out"], _ = _call_public_pretranspose(
            values, backend=backend, disable_state_update=disable_state_update
        )
        torch.cuda.synchronize()
        return values

    try:
        run("cake_gdn", view)
    except cake_gdn.CakeGDNUnsupportedError as error:
        assert "keep their vector alignment" in str(error), error
    else:
        raise AssertionError("backend='cake_gdn' served an alignment-breaking view")
    strided = run("auto", view)
    assert selected == [], selected
    contiguous = run("flashinfer", view.contiguous())
    for written in ("out", "state", "intermediate_state"):
        if strided[written] is not None:
            assert torch.equal(strided[written], contiguous[written]), written
    print(_STRIDE_FALLBACK_OK)


@pytest.mark.parametrize("case_name", tuple(_STRIDE_FALLBACK_CASES))
def test_public_pretranspose_decode_falls_back_on_alignment_breaking_strides(
    case_name,
):
    # A q, k, v or state view whose strides break the Cake kernels' vector alignment is
    # refused by backend="cake_gdn" before the row resolves; backend="auto" runs a
    # FlashInfer kernel on it, with the bits backend="flashinfer" gives on a contiguous
    # copy of the view (on sm_107a from B * HV = 512 "auto" runs the Rubin kernel, which
    # is bitwise equal to the generic one, unless a pool stride is not a multiple of 8
    # elements).  In a child process: a misaligned access would poison this one.
    _pretranspose_alignment_route(*_STRIDE_FALLBACK_CASES[case_name][:7])
    completed = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--cake-gdn-stride-fallback",
            case_name,
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    combined = completed.stdout + completed.stderr
    assert completed.returncode == 0, combined
    assert _STRIDE_FALLBACK_OK in completed.stdout, combined


def _run_public_decode_invalid_slot_child(case_name):
    if "fp32_" in case_name:
        tensors = _make_public_fp32_t1_validation_inputs()
        call = _call_public_fp32_t1_validation
    else:
        tensors = _make_bf16_serving_inputs(
            batch_size=4,
            seq_len=1,
            num_q_heads=4,
            num_v_heads=8,
            strided_inputs=True,
            cache_steps=0,
            pack_gates=False,
        )

        def call(values):
            return public_pretranspose_decode(
                q=values["q"],
                k=values["k"],
                v=values["v"],
                state=None,
                A_log=values["A_log"],
                a=values["a"],
                dt_bias=values["dt_bias"],
                b=values["b"],
                output=values["out"],
                initial_state=values["state"],
                initial_state_indices=values["initial_state_indices"],
                output_state_indices=values["output_state_indices"],
                backend="cake_gdn",
            )

    index_name = (
        "initial_state_indices" if "initial" in case_name else "output_state_indices"
    )
    invalid_value = (
        -2 if case_name.endswith("lower") else int(tensors["state"].shape[0])
    )
    tensors[index_name][0] = invalid_value
    if case_name.startswith("graph_"):
        tensors[index_name][0] = 0
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            call(tensors)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            call(tensors)
        tensors[index_name][0] = invalid_value
        torch.cuda.synchronize()
        graph.replay()
        stream.synchronize()
        return
    call(tensors)
    torch.cuda.synchronize()


@pytest.mark.parametrize(
    "case_name",
    (
        "fp32_initial_upper",
        "fp32_output_lower",
        "bf16_initial_lower",
        "bf16_output_upper",
        "graph_fp32_initial_upper",
        "graph_fp32_output_lower",
        "graph_bf16_initial_lower",
        "graph_bf16_output_upper",
    ),
)
def test_public_cake_gdn_decode_invalid_cuda_slots_fail_in_isolated_process(case_name):
    completed = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--cake-gdn-invalid-slot",
            case_name,
        ],
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, "FLASHINFER_CAKE_GDN_VALIDATE_SLOTS": "1"},
    )
    combined = completed.stdout + completed.stderr
    device_asserted = any(
        marker in combined
        for marker in ("device-side assert", "CUDA error", "_assert_async_cuda_kernel")
    )
    expected_slot_assertion = (
        "GDN non-CP decode initial_state_indices must contain"
        if "initial" in case_name
        else "GDN non-CP decode output_state_indices must contain"
    )
    exact_async_assertion = (
        "_assert_async_cuda_kernel" in combined and expected_slot_assertion in combined
    )
    assert completed.returncode != 0 or exact_async_assertion, combined
    assert device_asserted, combined


if (
    __name__ == "__main__"
    and len(sys.argv) == 3
    and sys.argv[1] == "--cake-gdn-invalid-slot"
):
    _run_public_decode_invalid_slot_child(sys.argv[2])

if (
    __name__ == "__main__"
    and len(sys.argv) == 3
    and sys.argv[1] == "--cake-gdn-stride-fallback"
):
    _run_pretranspose_stride_fallback_child(sys.argv[2])
