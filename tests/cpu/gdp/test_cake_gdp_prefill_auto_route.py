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

"""CPU-only routing matrix for ``chunk_gated_delta_product(..., backend="auto")``.

Exercises every qualified and unqualified boundary of the SM100 / SM103 Cake GDP
prefill automatic dispatch predicate without requiring a GPU.
"""

from __future__ import annotations

import sys
import types

import pytest
import torch

import flashinfer.cake_gdp_backend as cake_backend
from flashinfer.cake_gdp_backend import cake_jit as cake_loader
from flashinfer.gdp_prefill import chunk_gated_delta_product

K = 128
V = 64
STATE_ELEMENTS = V * K


class _FakeCuda(torch.Tensor):
    address: int = 0
    dev_index: int = 0

    @property
    def device(self) -> torch.device:
        return torch.device("cuda", self.dev_index)

    def get_device(self) -> int:
        return self.dev_index

    def data_ptr(self) -> int:
        return self.address


def _fake(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    *,
    address: int = 0x100000,
    stride: tuple[int, ...] | None = None,
    device_index: int = 0,
    requires_grad: bool = False,
) -> torch.Tensor:
    meta = (
        torch.empty(shape, dtype=dtype, device="meta")
        if stride is None
        else torch.empty_strided(shape, stride, dtype=dtype, device="meta")
    )
    tensor = torch.Tensor._make_subclass(_FakeCuda, meta, require_grad=requires_grad)
    tensor.address = address
    tensor.dev_index = device_index
    return tensor


def _qualified_call(
    *,
    lens: tuple[int, ...] = (128, 64),
    H: int = 24,
    n: int = 3,
    io_dtype: torch.dtype = torch.bfloat16,
    g_dtype: torch.dtype | None = torch.float32,
    beta_dtype: torch.dtype | None = torch.float32,
    cu_dtype: torch.dtype = torch.int32,
    cu_cpu_dtype: torch.dtype = torch.int32,
    include_cu_cpu: bool = True,
) -> dict:
    N = len(lens)
    T = sum(lens)
    offsets = [0]
    for length in lens:
        offsets.append(offsets[-1] + length)
    return dict(
        q=_fake((T, H, K), io_dtype, address=0x100000),
        k=_fake((T * n, H, K), io_dtype, address=0x200000),
        v=_fake((T * n, H, V), io_dtype, address=0x300000),
        g=None if g_dtype is None else _fake((T, H), g_dtype, address=0x400000),
        beta=(
            None
            if beta_dtype is None
            else _fake((T * n, H), beta_dtype, address=0x500000)
        ),
        num_householder=n,
        scale=None,
        initial_state=None,
        output_final_state=False,
        cu_seqlens=_fake((N + 1,), cu_dtype, address=0x600000),
        use_qk_l2norm_in_kernel=False,
        output=None,
        output_state=None,
        backend="auto",
        state_indices=None,
        cu_seqlens_cpu=(
            torch.tensor(offsets, dtype=cu_cpu_dtype) if include_cu_cpu else None
        ),
    )


def _dispatch(monkeypatch: pytest.MonkeyPatch, capability: tuple[int, int], **kwargs):
    seen: list[str] = []
    recorded: dict = {}

    def cake_stub(*args, **kw):
        seen.append("cake")
        recorded.update(kw)
        return "cake_result"

    def cudnn_stub(*args, **kw):
        seen.append("cudnn")
        recorded.update(kw)
        return "cudnn_result"

    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda device=None: capability
    )
    monkeypatch.setattr(cake_backend, "cake_chunk_gated_delta_product", cake_stub)
    fake_cudnn = types.ModuleType("flashinfer.cudnn")
    fake_cudnn.cudnn_chunk_gated_delta_product = cudnn_stub  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "flashinfer.cudnn", fake_cudnn)

    result = chunk_gated_delta_product(**kwargs)
    assert len(seen) == 1
    return seen[0], result, recorded


@pytest.mark.cpu_only
@pytest.mark.parametrize("capability", [(10, 0), (10, 3)], ids=["sm100", "sm103"])
@pytest.mark.parametrize("H", [1, 24, 80])
@pytest.mark.parametrize("use_qk_l2norm", [False, True])
def test_auto_selects_cake_on_qualified_blackwell_dense_fp32(
    monkeypatch, capability, H, use_qk_l2norm
):
    N = 2
    args = _qualified_call(H=H)
    args.update(
        initial_state=_fake((N, H, V, K), torch.float32, address=0x700000),
        output_state=_fake((N, H, V, K), torch.float32, address=0x800000),
        output=_fake((192, H, V), torch.bfloat16, address=0x900000),
        output_final_state=True,
        use_qk_l2norm_in_kernel=use_qk_l2norm,
        scale=0.125,
    )
    chosen, result, recorded = _dispatch(monkeypatch, capability, **args)
    assert chosen == "cake" and result == "cake_result"
    assert recorded["cu_seqlens_cpu"] is args["cu_seqlens_cpu"]
    assert recorded["use_qk_l2norm_in_kernel"] is use_qk_l2norm


@pytest.mark.cpu_only
@pytest.mark.parametrize("capability", [(10, 0), (10, 3)], ids=["sm100", "sm103"])
@pytest.mark.parametrize(
    "variant",
    [
        "g_none",
        "beta_none",
        "g_bf16",
        "g_fp16",
        "beta_bf16",
        "cu_int64",
        "cu_cpu_int64",
        "empty_batch_both_none",
        "zero_tokens_both_none",
        "dense_fp32_alloc_output_state",
        "dense_bf16_read_only",
        "dense_bf16_explicit_output",
        "dense_bf16_padded_output",
        "dense_bf16_no_initial_explicit_output",
        "strided_q_and_output",
        "pool_fp32_inplace",
        "pool_fp32_disjoint",
        "pool_fp32_padded_stride",
        "pool_bf16_inplace",
        "pool_bf16_disjoint_int64_slots",
        "pool_read_only",
        "pool_write_only",
    ],
)
def test_auto_selects_cake_on_qualified_variants(monkeypatch, capability, variant):
    H, N, N_pool = 4, 2, 5
    args = _qualified_call(H=H)
    if variant == "g_none":
        args["g"] = None
    elif variant == "beta_none":
        args["beta"] = None
    elif variant == "g_bf16":
        args["g"] = _fake((192, H), torch.bfloat16, address=0x400000)
    elif variant == "g_fp16":
        args["g"] = _fake((192, H), torch.float16, address=0x400000)
    elif variant == "beta_bf16":
        args["beta"] = _fake((192 * 3, H), torch.bfloat16, address=0x500000)
    elif variant == "cu_int64":
        args["cu_seqlens"] = _fake((N + 1,), torch.int64, address=0x600000)
    elif variant == "cu_cpu_int64":
        args["cu_seqlens_cpu"] = args["cu_seqlens_cpu"].to(torch.int64)
    elif variant == "empty_batch_both_none":
        args = _qualified_call(lens=(), H=H, g_dtype=None, beta_dtype=None)
    elif variant == "zero_tokens_both_none":
        args = _qualified_call(lens=(0, 0), H=H, g_dtype=None, beta_dtype=None)
    elif variant == "dense_fp32_alloc_output_state":
        args.update(
            initial_state=_fake((N, H, V, K), torch.float32, address=0x700000),
            output_final_state=True,
            output_state=None,
        )
    elif variant == "dense_bf16_read_only":
        args.update(
            initial_state=_fake((N, H, V, K), torch.bfloat16, address=0x700000),
            output_final_state=False,
        )
    elif variant == "dense_bf16_explicit_output":
        args.update(
            initial_state=_fake((N, H, V, K), torch.bfloat16, address=0x700000),
            output_state=_fake((N, H, V, K), torch.bfloat16, address=0x800000),
            output_final_state=True,
        )
    elif variant == "dense_bf16_padded_output":
        slot = H * STATE_ELEMENTS + 16
        args.update(
            initial_state=_fake(
                (N, H, V, K),
                torch.bfloat16,
                address=0x700000,
                stride=(slot, STATE_ELEMENTS, K, 1),
            ),
            output_state=_fake(
                (N, H, V, K),
                torch.bfloat16,
                address=0x800000,
                stride=(slot, STATE_ELEMENTS, K, 1),
            ),
            output_final_state=True,
        )
    elif variant == "dense_bf16_no_initial_explicit_output":
        args.update(
            initial_state=None,
            output_state=_fake((N, H, V, K), torch.bfloat16, address=0x800000),
            output_final_state=True,
        )
    elif variant == "strided_q_and_output":
        args["q"] = _fake(
            (192, H, K), torch.bfloat16, address=0x100000, stride=((H + 2) * K, K, 1)
        )
        args["output"] = _fake(
            (192, H, V), torch.bfloat16, address=0x900000, stride=((H + 2) * V, V, 1)
        )
    elif variant == "pool_fp32_inplace":
        pool = _fake((N_pool, H, V, K), torch.float32, address=0x1000000)
        args.update(
            initial_state=pool,
            output_state=pool,
            output_final_state=True,
            state_indices=_fake((N,), torch.int32, address=0xA00000),
        )
    elif variant == "pool_fp32_disjoint":
        args.update(
            initial_state=_fake((N_pool, H, V, K), torch.float32, address=0x1000000),
            output_state=_fake((N_pool, H, V, K), torch.float32, address=0x3000000),
            output_final_state=True,
            state_indices=_fake((N,), torch.int32, address=0xA00000),
        )
    elif variant == "pool_fp32_padded_stride":
        slot = H * STATE_ELEMENTS + 12
        pool = _fake(
            (N_pool, H, V, K),
            torch.float32,
            address=0x1000000,
            stride=(slot, STATE_ELEMENTS, K, 1),
        )
        args.update(
            initial_state=pool,
            output_state=pool,
            output_final_state=True,
            state_indices=_fake((N,), torch.int32, address=0xA00000),
        )
    elif variant == "pool_bf16_inplace":
        pool = _fake((N_pool, H, V, K), torch.bfloat16, address=0x1000000)
        args.update(
            initial_state=pool,
            output_state=pool,
            output_final_state=True,
            state_indices=_fake((N,), torch.int32, address=0xA00000),
        )
    elif variant == "pool_bf16_disjoint_int64_slots":
        args.update(
            initial_state=_fake((N_pool, H, V, K), torch.bfloat16, address=0x1000000),
            output_state=_fake((N_pool, H, V, K), torch.bfloat16, address=0x3000000),
            output_final_state=True,
            state_indices=_fake((N,), torch.int64, address=0xA00000),
        )
    elif variant == "pool_read_only":
        pool = _fake((N_pool, H, V, K), torch.float32, address=0x1000000)
        args.update(
            initial_state=pool,
            output_state=None,
            output_final_state=False,
            state_indices=_fake((N,), torch.int32, address=0xA00000),
        )
    elif variant == "pool_write_only":
        pool = _fake((N_pool, H, V, K), torch.bfloat16, address=0x1000000)
        args.update(
            initial_state=None,
            output_state=pool,
            output_final_state=True,
            state_indices=_fake((N,), torch.int32, address=0xA00000),
        )
    chosen, _, _ = _dispatch(monkeypatch, capability, **args)
    assert chosen == "cake", variant


@pytest.mark.cpu_only
@pytest.mark.parametrize("capability", [(8, 0), (9, 0), (10, 7), (12, 0)])
def test_auto_falls_back_to_cudnn_outside_sm100_sm103(monkeypatch, capability):
    args = _qualified_call()
    chosen, result, _ = _dispatch(monkeypatch, capability, **args)
    assert chosen == "cudnn" and result == "cudnn_result"


@pytest.mark.cpu_only
@pytest.mark.parametrize("capability", [(10, 0), (10, 3)], ids=["sm100", "sm103"])
@pytest.mark.parametrize(
    "case",
    [
        "no_cu_seqlens_cpu",
        "cu_seqlens_cpu_on_cuda",
        "cu_seqlens_cpu_wrong_len",
        "cu_seqlens_cpu_float",
        "cu_seqlens_cpu_2d",
        "explicit_cudnn_backend",
        "n_1",
        "n_2",
        "n_4",
        "n_bool",
        "fp16_qkv",
        "fp16_output",
        "k_64",
        "v_128",
        "gqa_heads",
        "gva_heads",
        "both_g_and_beta_none",
        "beta_fp16",
        "bad_g_shape",
        "bad_beta_shape",
        "cross_device_k",
        "dense_bf16_alloc_output_state",
        "dense_split_fp32_to_bf16",
        "dense_split_bf16_to_fp32",
        "dense_fp16_initial_state",
        "dense_fp16_output_state",
        "dense_noncontiguous_fp32_output_state",
        "dense_unaligned_bf16_output_state",
        "dense_output_requires_grad",
        "dense_output_state_requires_grad",
        "pool_no_output_state",
        "pool_dtype_mismatch",
        "pool_fp16",
        "pool_unaligned_fp32_base",
        "pool_unaligned_bf16_base",
        "pool_bad_slot_stride_mod",
        "pool_bad_slot_stride_small",
        "pool_non_dense_inner",
        "pool_partial_overlap",
        "pool_dlpack_overlap",
        "pool_output_requires_grad",
        "pool_wrong_indices_shape",
        "pool_float_indices",
    ],
)
def test_auto_falls_back_to_cudnn_on_unqualified_calls(monkeypatch, capability, case):
    H, N, N_pool = 4, 2, 5
    args = _qualified_call(H=H)
    if case == "no_cu_seqlens_cpu":
        args["cu_seqlens_cpu"] = None
    elif case == "cu_seqlens_cpu_on_cuda":
        args["cu_seqlens_cpu"] = _fake((N + 1,), torch.int32, address=0x610000)
    elif case == "cu_seqlens_cpu_wrong_len":
        args["cu_seqlens_cpu"] = torch.tensor([0, 192], dtype=torch.int32)
    elif case == "cu_seqlens_cpu_float":
        args["cu_seqlens_cpu"] = torch.tensor([0.0, 128.0, 192.0], dtype=torch.float32)
    elif case == "cu_seqlens_cpu_2d":
        args["cu_seqlens_cpu"] = torch.tensor([[0, 128, 192]], dtype=torch.int32)
    elif case == "explicit_cudnn_backend":
        args["backend"] = "cudnn"
    elif case == "n_1":
        args = _qualified_call(H=H, n=1)
    elif case == "n_2":
        args = _qualified_call(H=H, n=2)
    elif case == "n_4":
        args = _qualified_call(H=H, n=4)
    elif case == "n_bool":
        args["num_householder"] = True
    elif case == "fp16_qkv":
        args = _qualified_call(H=H, io_dtype=torch.float16)
    elif case == "fp16_output":
        args["output"] = _fake((192, H, V), torch.float16, address=0x900000)
    elif case == "k_64":
        args["q"] = _fake((192, H, 64), torch.bfloat16, address=0x100000)
        args["k"] = _fake((192 * 3, H, 64), torch.bfloat16, address=0x200000)
    elif case == "v_128":
        args["v"] = _fake((192 * 3, H, 128), torch.bfloat16, address=0x300000)
    elif case == "gqa_heads":
        args["k"] = _fake((192 * 3, 2, K), torch.bfloat16, address=0x200000)
        args["v"] = _fake((192 * 3, 2, V), torch.bfloat16, address=0x300000)
    elif case == "gva_heads":
        args["v"] = _fake((192 * 3, 8, V), torch.bfloat16, address=0x300000)
    elif case == "both_g_and_beta_none":
        args["g"] = None
        args["beta"] = None
    elif case == "beta_fp16":
        args["beta"] = _fake((192 * 3, H), torch.float16, address=0x500000)
    elif case == "bad_g_shape":
        args["g"] = _fake((192, H + 1), torch.float32, address=0x400000)
    elif case == "bad_beta_shape":
        args["beta"] = _fake((192, H), torch.float32, address=0x500000)
    elif case == "cross_device_k":
        args["k"] = _fake(
            (192 * 3, H, K), torch.bfloat16, address=0x200000, device_index=1
        )
    elif case == "dense_bf16_alloc_output_state":
        args.update(
            initial_state=_fake((N, H, V, K), torch.bfloat16, address=0x700000),
            output_final_state=True,
            output_state=None,
        )
    elif case == "dense_split_fp32_to_bf16":
        args.update(
            initial_state=_fake((N, H, V, K), torch.float32, address=0x700000),
            output_state=_fake((N, H, V, K), torch.bfloat16, address=0x800000),
            output_final_state=True,
        )
    elif case == "dense_split_bf16_to_fp32":
        args.update(
            initial_state=_fake((N, H, V, K), torch.bfloat16, address=0x700000),
            output_state=_fake((N, H, V, K), torch.float32, address=0x800000),
            output_final_state=True,
        )
    elif case == "dense_fp16_initial_state":
        args.update(
            initial_state=_fake((N, H, V, K), torch.float16, address=0x700000),
            output_final_state=False,
        )
    elif case == "dense_fp16_output_state":
        args.update(
            initial_state=_fake((N, H, V, K), torch.float16, address=0x700000),
            output_state=_fake((N, H, V, K), torch.float16, address=0x800000),
            output_final_state=True,
        )
    elif case == "dense_noncontiguous_fp32_output_state":
        slot = H * STATE_ELEMENTS + 16
        args.update(
            output_state=_fake(
                (N, H, V, K),
                torch.float32,
                address=0x800000,
                stride=(slot, STATE_ELEMENTS, K, 1),
            ),
            output_final_state=True,
        )
    elif case == "dense_unaligned_bf16_output_state":
        args.update(
            output_state=_fake((N, H, V, K), torch.bfloat16, address=0x800002),
            output_final_state=True,
        )
    elif case == "dense_output_requires_grad":
        args["output"] = _fake(
            (192, H, V), torch.bfloat16, address=0x900000, requires_grad=True
        )
    elif case == "dense_output_state_requires_grad":
        args.update(
            output_state=_fake(
                (N, H, V, K), torch.float32, address=0x800000, requires_grad=True
            ),
            output_final_state=True,
        )
    elif case == "pool_no_output_state":
        args.update(
            initial_state=_fake((N_pool, H, V, K), torch.float32, address=0x1000000),
            output_state=None,
            output_final_state=True,
            state_indices=_fake((N,), torch.int32, address=0xA00000),
        )
    elif case == "pool_dtype_mismatch":
        args.update(
            initial_state=_fake((N_pool, H, V, K), torch.float32, address=0x1000000),
            output_state=_fake((N_pool, H, V, K), torch.bfloat16, address=0x3000000),
            output_final_state=True,
            state_indices=_fake((N,), torch.int32, address=0xA00000),
        )
    elif case == "pool_fp16":
        pool = _fake((N_pool, H, V, K), torch.float16, address=0x1000000)
        args.update(
            initial_state=pool,
            output_state=pool,
            output_final_state=True,
            state_indices=_fake((N,), torch.int32, address=0xA00000),
        )
    elif case == "pool_unaligned_fp32_base":
        pool = _fake((N_pool, H, V, K), torch.float32, address=0x1000004)
        args.update(
            initial_state=pool,
            output_state=pool,
            output_final_state=True,
            state_indices=_fake((N,), torch.int32, address=0xA00000),
        )
    elif case == "pool_unaligned_bf16_base":
        pool = _fake((N_pool, H, V, K), torch.bfloat16, address=0x1000002)
        args.update(
            initial_state=pool,
            output_state=pool,
            output_final_state=True,
            state_indices=_fake((N,), torch.int32, address=0xA00000),
        )
    elif case == "pool_bad_slot_stride_mod":
        slot = H * STATE_ELEMENTS + 2
        pool = _fake(
            (N_pool, H, V, K),
            torch.bfloat16,
            address=0x1000000,
            stride=(slot, STATE_ELEMENTS, K, 1),
        )
        args.update(
            initial_state=pool,
            output_state=pool,
            output_final_state=True,
            state_indices=_fake((N,), torch.int32, address=0xA00000),
        )
    elif case == "pool_bad_slot_stride_small":
        pool = _fake(
            (N_pool, H, V, K),
            torch.float32,
            address=0x1000000,
            stride=(H * STATE_ELEMENTS - 4, STATE_ELEMENTS, K, 1),
        )
        args.update(
            initial_state=pool,
            output_state=pool,
            output_final_state=True,
            state_indices=_fake((N,), torch.int32, address=0xA00000),
        )
    elif case == "pool_non_dense_inner":
        pool = _fake(
            (N_pool, H, V, K),
            torch.float32,
            address=0x1000000,
            stride=(H * STATE_ELEMENTS * 2, STATE_ELEMENTS * 2, K * 2, 2),
        )
        args.update(
            initial_state=pool,
            output_state=pool,
            output_final_state=True,
            state_indices=_fake((N,), torch.int32, address=0xA00000),
        )
    elif case == "pool_partial_overlap":
        stride = (H * STATE_ELEMENTS, STATE_ELEMENTS, K, 1)
        args.update(
            initial_state=_fake(
                (N_pool - 1, H, V, K), torch.float32, address=0x1000000, stride=stride
            ),
            output_state=_fake(
                (N_pool - 1, H, V, K),
                torch.float32,
                address=0x1000000 + H * STATE_ELEMENTS * 4,
                stride=stride,
            ),
            output_final_state=True,
            state_indices=_fake((N,), torch.int32, address=0xA00000),
        )
    elif case == "pool_dlpack_overlap":
        stride = (H * STATE_ELEMENTS, STATE_ELEMENTS, K, 1)
        args.update(
            initial_state=_fake(
                (N_pool, H, V, K), torch.bfloat16, address=0x1000000, stride=stride
            ),
            output_state=_fake(
                (N_pool - 1, H, V, K),
                torch.bfloat16,
                address=0x1000000,
                stride=stride,
            ),
            output_final_state=True,
            state_indices=_fake((N,), torch.int32, address=0xA00000),
        )
    elif case == "pool_output_requires_grad":
        pool = _fake(
            (N_pool, H, V, K), torch.float32, address=0x1000000, requires_grad=True
        )
        args.update(
            initial_state=pool,
            output_state=pool,
            output_final_state=True,
            state_indices=_fake((N,), torch.int32, address=0xA00000),
        )
    elif case == "pool_wrong_indices_shape":
        pool = _fake((N_pool, H, V, K), torch.float32, address=0x1000000)
        args.update(
            initial_state=pool,
            output_state=pool,
            output_final_state=True,
            state_indices=_fake((N + 1,), torch.int32, address=0xA00000),
        )
    elif case == "pool_float_indices":
        pool = _fake((N_pool, H, V, K), torch.float32, address=0x1000000)
        args.update(
            initial_state=pool,
            output_state=pool,
            output_final_state=True,
            state_indices=_fake((N,), torch.float32, address=0xA00000),
        )

    chosen, result, _ = _dispatch(monkeypatch, capability, **args)
    assert chosen == "cudnn" and result == "cudnn_result", case


@pytest.mark.cpu_only
def test_auto_still_refuses_cake_only_kwargs_on_blackwell(monkeypatch):
    args = _qualified_call()
    slots = _fake((2,), torch.int32, address=0xA00000)
    seed = _fake((1,), torch.int64, address=0xB00000)
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda device=None: (10, 0)
    )
    for extra in ({"output_state_indices": slots}, {"rand_seed": seed}):
        with pytest.raises(ValueError, match='backend="cake"'):
            chunk_gated_delta_product(**args, **extra)


@pytest.mark.cpu_only
def test_auto_falls_back_when_cake_route_or_state_form_unavailable(monkeypatch):
    args = _qualified_call()
    monkeypatch.setattr(
        cake_backend, "is_cake_gdp_prefill_supported", lambda device, n=None: False
    )
    chosen, _, _ = _dispatch(monkeypatch, (10, 0), **args)
    assert chosen == "cudnn"

    monkeypatch.setattr(
        cake_backend, "is_cake_gdp_prefill_supported", lambda device, n=None: True
    )
    monkeypatch.setattr(cake_loader, "v6_state_forms", lambda arch: frozenset())
    chosen, _, _ = _dispatch(monkeypatch, (10, 3), **args)
    assert chosen == "cudnn"


@pytest.mark.cpu_only
def test_backend_value_is_validated():
    args = _qualified_call()
    args["backend"] = "cutlass"
    with pytest.raises(
        ValueError, match='"auto", "cudnn", "cake" or "triton_sm12x"'
    ) as info:
        chunk_gated_delta_product(**args)
    assert "'cutlass'" in str(info.value)

    args.update(backend="cake", cu_seqlens=None)
    with pytest.raises(ValueError, match="cu_seqlens is required"):
        chunk_gated_delta_product(**args)


@pytest.mark.cpu_only
def test_triton_sm12x_rejects_checkpoint_options():
    args = _qualified_call(H=4)
    args["backend"] = "triton_sm12x"
    buffer = _fake((3, 4, V, K), torch.float32, address=0xA00000)
    for extra in (
        {"checkpoint_every_n_tokens": 192},
        {"checkpoint_after_block": True},
        {"checkpoint_dtype": torch.float32},
        {"state_checkpoints": buffer},
    ):
        with pytest.raises(ValueError, match="triton_sm12x.*checkpoints"):
            chunk_gated_delta_product(**args, **extra)


@pytest.mark.cpu_only
@pytest.mark.parametrize("pool", [False, True])
def test_checkpoint_auto_dispatch(monkeypatch, pool):
    args = _qualified_call(H=4)
    buffer = _fake((3, 4, V, K), torch.float32, address=0xA00000)
    args.update(
        checkpoint_every_n_tokens=192,
        checkpoint_after_block=True,
        checkpoint_dtype=torch.float32,
        state_checkpoints=buffer,
    )
    if pool:
        args.update(
            initial_state=_fake((4, 4, V, K), torch.float32, address=0x700000),
            state_indices=_fake((2,), torch.int32, address=0x800000),
        )
    chosen, _, recorded = _dispatch(monkeypatch, (10, 3), **args)
    assert chosen == ("cudnn" if pool else "cake")
    assert recorded["checkpoint_every_n_tokens"] == 192
    assert recorded["checkpoint_after_block"] is True
    assert recorded["checkpoint_dtype"] == torch.float32
    assert recorded["state_checkpoints"] is buffer
