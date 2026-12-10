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

Programmatic dependent launch of the Cake fused QK RMSNorm + NeoX RoPE + paged
KV append kernels (BF16 and FP8) behind the kernel that writes ``qkv``.

With ``enable_pdl=True`` the kernel may launch while the preceding kernel on the
stream still runs; it waits for that kernel before it reads ``qkv`` and before
any store.  Two producers write ``qkv`` right before the call:

* a kernel that triggers its dependents first, spins and only then copies the
  real ``qkv`` over a decoy, so a call that read ``qkv`` early would see the
  decoy;
* the QKV projection GEMM (``torch.matmul`` through cuBLAS).

Every call with ``enable_pdl=True`` must write the same bytes as a call with
``enable_pdl=False`` on the ``qkv`` the producer wrote: eagerly, over repeated
calls whose producer output changes, and under CUDA graph replay with the
producer output changing between replays.  The captured edge from the producer
to the kernel is programmatic exactly where the package takes a pdl build
(SM100 / SM103 on the problems ``PDL_POLICY`` admits, the build the policy names
for each card); every other call is a plain launch.  A launch that takes a CTA
cap runs at the smallest dynamic shared memory that holds the kernel to that
many CTAs per SM: an FP8 build takes it as ``max_ctas_per_sm``, a BF16 8/1
prefill pdl build on SM100 (B200, GB200) from its own binding, which reads the
SM count and the grid (``cta_cap`` of the SM100 library); for a BF16 build that
is a change of the launch (the kernel would hold more CTAs without it).  A
capped build's first call may be inside a CUDA graph capture.
"""

from __future__ import annotations

import ctypes
import sys
import threading
from dataclasses import dataclass, field
from typing import Any, Callable

import pytest
import torch

import flashinfer.cake_fused_qk_rope_append as bf16_api
import flashinfer.cake_fused_qk_rope_fp8_append as fp8_api
from flashinfer.cake_fused_qk_rope_append_backend import cake_jit as bf16_loader
from flashinfer.cake_fused_qk_rope_fp8_append_backend import cake_jit as fp8_loader
from flashinfer.jit import env as jit_env
from flashinfer.jit.core import (
    gen_jit_spec,
    sm90a_nvcc_flags,
    sm100a_nvcc_flags,
    sm103a_nvcc_flags,
)
from flashinfer.jit.utils import write_if_different

HEAD_DIM = 128
# Long enough that the call is submitted and resident well before the producer
# writes ``qkv`` (about half a millisecond at 2 GHz).
_SPIN_CYCLES = 1_000_000
# The producer's output generation of every call: repeated, changing calls.
_EAGER_GENERATIONS = (0, 1, 1, 2)
_GRAPH_GENERATIONS = (3, 0, 3, 1)
_GENERATIONS = 4
_GEMM_K = 512
# CUgraphDependencyType of a captured edge.
_DEFAULT_EDGE = 0
_PROGRAMMATIC_EDGE = 1
_ARCH_FLAGS = {
    "sm_90a": sm90a_nvcc_flags,
    "sm_100a": sm100a_nvcc_flags,
    "sm_103a": sm103a_nvcc_flags,
}

_PRODUCER_SOURCE = r"""
#include <cuda_runtime.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>

#include <cstdint>

using tvm::ffi::TensorView;

__global__ void TriggerThenCopyKernel(uint4* out, const uint4* in, int64_t words,
                                      int64_t spin_cycles) {
  // Let the dependent launch start now, before anything is written.
  asm volatile("griddepcontrol.launch_dependents;");
  const int64_t start = clock64();
  while (clock64() - start < spin_cycles) {
  }
  for (int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x; i < words;
       i += int64_t(gridDim.x) * blockDim.x) {
    out[i] = in[i];
  }
}

void DelayedCopy(TensorView out, TensorView in, int64_t spin_cycles) {
  TVM_FFI_ICHECK(out.device().device_type == kDLCUDA && out.IsContiguous() &&
                 in.IsContiguous())
      << "expected contiguous CUDA tensors";
  const int64_t bytes = out.numel() * out.dtype().bits / 8;
  TVM_FFI_ICHECK(bytes == in.numel() * in.dtype().bits / 8 && bytes % 16 == 0)
      << "size mismatch";
  const DLDevice device = out.device();
  int sms = 0;
  TVM_FFI_ICHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount,
                                        device.device_id) == cudaSuccess);
  const auto stream =
      static_cast<cudaStream_t>(TVMFFIEnvGetStream(device.device_type, device.device_id));
  // One resident CTA per SM: every CTA triggers before the dependent can occupy a slot.
  TriggerThenCopyKernel<<<sms, 256, 0, stream>>>(static_cast<uint4*>(out.data_ptr()),
                                                 static_cast<const uint4*>(in.data_ptr()),
                                                 bytes / 16, spin_cycles);
  const cudaError_t status = cudaGetLastError();
  TVM_FFI_ICHECK(status == cudaSuccess) << cudaGetErrorString(status);
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(delayed_copy, DelayedCopy);
"""


def _device() -> torch.device:
    return torch.device("cuda:0")


def _arch() -> str:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    arch = bf16_loader.arch_for_capability(torch.cuda.get_device_capability(_device()))
    if arch is None:
        pytest.skip("the Cake fused QK RoPE append packages ship no build here")
    return arch


@pytest.fixture(scope="module")
def producer():
    arch = _arch()
    name = f"test_cake_fused_qk_rope_append_pdl_producer_{arch}"
    source = jit_env.FLASHINFER_GEN_SRC_DIR / name / "producer.cu"
    write_if_different(source, _PRODUCER_SOURCE)
    spec = gen_jit_spec(name, [source], extra_cuda_cflags=_ARCH_FLAGS[arch])
    return spec.build_and_load()


# ----------------------------------------------------------------------------------------------
# Problems


@dataclass
class Problem:
    """One call of a package on static buffers: ``call(enable_pdl)`` reads ``qkv``
    and writes ``outputs``; ``reset`` restores the outputs' pre-call bytes."""

    qkv: torch.Tensor
    outputs: list[torch.Tensor]
    pristine: list[torch.Tensor]
    call: Callable[[bool], Any]
    stage: Callable[[bool], str]
    sources: list[torch.Tensor] = field(default_factory=list)
    cap: Callable[[str], int] = lambda stage: 0

    def reset(self) -> None:
        for out, initial in zip(self.outputs, self.pristine, strict=True):
            out.copy_(initial)

    def snapshot(self) -> list[torch.Tensor]:
        return [out.view(torch.uint8).clone() for out in self.outputs]


def _layout(q_lens, ctx_lens, page_size, generator):
    seq_lens = [c + q for c, q in zip(ctx_lens, q_lens, strict=True)]
    pages = [max(1, (s + page_size - 1) // page_size) for s in seq_lens]
    total = sum(pages) + 2
    perm = torch.randperm(total, generator=generator)
    page_indices = torch.zeros((len(q_lens), max(pages)), dtype=torch.int32)
    cursor = 0
    for b, n in enumerate(pages):
        page_indices[b, :n] = perm[cursor : cursor + n].to(torch.int32)
        cursor += n
    q_indptr = torch.zeros(len(q_lens) + 1, dtype=torch.int32)
    q_indptr[1:] = torch.cumsum(torch.tensor(q_lens, dtype=torch.int32), 0)
    half = HEAD_DIM // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, dtype=torch.float64) / half))
    freqs = torch.outer(torch.arange(max(seq_lens) + 1, dtype=torch.float64), inv_freq)
    cos_sin = torch.cat([freqs.cos(), freqs.sin()], dim=1).to(torch.float32)
    device = _device()
    return dict(
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32, device=device),
        q_indptr=q_indptr.to(device),
        page_indices=page_indices.to(device),
        cos_sin=cos_sin.to(device),
        total_pages=total,
        rows=int(q_indptr[-1]),
    )


def _sources(rows, width, generator):
    """The producer's ``qkv`` of every generation and the decoy it overwrites."""
    device = _device()
    out = [
        torch.randn((rows, width), generator=generator, dtype=torch.float32)
        .to(torch.bfloat16)
        .to(device)
        for _ in range(_GENERATIONS + 1)
    ]
    return out[:-1], out[-1]


def _bf16_problem(case) -> Problem:
    g = torch.Generator(device="cpu").manual_seed(case.seed)
    hq, hkv = case.heads
    lay = _layout(case.q_lens, case.ctx_lens, case.page_size, g)
    device, rows = _device(), lay["rows"]
    sources, decoy = _sources(rows, (hq + 2 * hkv) * HEAD_DIM, g)
    weight = (torch.rand(HEAD_DIM, generator=g) + 0.5).float().to(device)
    cache_shape = (lay["total_pages"], case.page_size, hkv, HEAD_DIM)
    kc0 = torch.randn(cache_shape, generator=g).to(torch.bfloat16).to(device)
    vc0 = torch.randn(cache_shape, generator=g).to(torch.bfloat16).to(device)
    oq0 = torch.full((rows, hq, HEAD_DIM), 1234.0, dtype=torch.bfloat16, device=device)
    kc, vc, oq = kc0.clone(), vc0.clone(), oq0.clone()
    qkv = decoy.clone()

    def call(enable_pdl: bool) -> Any:
        return bf16_api.cake_fused_qk_rmsnorm_rope_append_paged_kv_cache(
            qkv,
            lay["cos_sin"],
            lay["seq_lens"],
            lay["q_indptr"],
            lay["page_indices"],
            kc,
            vc,
            num_q_heads=hq,
            num_kv_heads=hkv,
            qk_norm_policy=2,
            q_norm_weight=weight,
            k_norm_weight=weight,
            out_q=oq,
            enable_pdl=enable_pdl,
        )

    def stage(enable_pdl: bool) -> str:
        return bf16_loader.stage_for(
            hq,
            hkv,
            arch=bf16_loader.device_arch(0),
            num_rows=rows,
            num_requests=len(case.q_lens),
            page_size=case.page_size,
            num_sms=bf16_loader.sm_count(0),
            qk_norm_policy=2,
            enable_pdl=enable_pdl,
        )

    def cap(name: str) -> int:
        # the cap the SM100 binding of a capped build takes for this launch
        arch = bf16_loader.device_arch(0)
        if name not in _BF16_CAPPED or arch != "sm_100a":
            return 0
        record = bf16_loader.MODULES[name]
        grid = bf16_loader.launch_grid(
            record,
            num_rows=rows,
            num_requests=len(case.q_lens),
            page_size=case.page_size,
        )
        module = bf16_loader.load(name, arch)
        return int(module.cta_cap(bf16_loader.sm_count(0), grid[0] * grid[1] * grid[2]))

    return Problem(
        qkv, [oq, kc, vc], [oq0, kc0, vc0], call, stage, [*sources, decoy], cap
    )


def _fp8_problem(case) -> Problem:
    g = torch.Generator(device="cpu").manual_seed(case.seed)
    hq, hkv = case.heads
    lay = _layout(case.q_lens, case.ctx_lens, case.page_size, g)
    device, rows, batch = _device(), lay["rows"], len(case.q_lens)
    sources, decoy = _sources(rows, (hq + 2 * hkv) * HEAD_DIM, g)
    weight = (torch.rand(HEAD_DIM, generator=g) + 0.5).float().to(device)
    cache_shape = (lay["total_pages"], case.page_size, hkv, HEAD_DIM)

    def fp8(shape):
        t = torch.empty(shape, dtype=torch.float8_e4m3fn, device=device)
        t.view(torch.uint8).copy_(
            torch.randint(0, 0x7F, shape, generator=g, dtype=torch.uint8)
        )
        return t

    kc0, vc0, oq0 = fp8(cache_shape), fp8(cache_shape), fp8((rows, hq, HEAD_DIM))
    max_seqlen = max(case.q_lens) if case.prefill else 0
    if case.prefill:
        qs_shape: tuple[int, ...] = (batch, hq, (max_seqlen + 127) // 128 * 128)
    else:
        qs_shape = (rows, hq)
    qs0 = torch.full(qs_shape, float("nan"), device=device)
    flags0 = torch.full((batch, hkv), 7, dtype=torch.int32, device=device)
    kc, vc, oq, qs, flags = (t.clone() for t in (kc0, vc0, oq0, qs0, flags0))
    k_scale = torch.tensor([0.02], dtype=torch.float32, device=device)
    v_scale = torch.tensor([0.03], dtype=torch.float32, device=device)
    qkv = decoy.clone()

    def call(enable_pdl: bool) -> Any:
        return fp8_api.cake_fused_qk_rmsnorm_rope_quantize_fp8_append_paged_kv_cache(
            qkv,
            lay["cos_sin"],
            lay["seq_lens"],
            lay["q_indptr"],
            lay["page_indices"],
            (kc, vc),
            case.prefill,
            k_scale,
            v_scale,
            1,
            max_seqlen=max_seqlen,
            q_norm_weight=weight,
            k_norm_weight=weight,
            qk_norm_policy=2,
            out_q=oq,
            q_scale=qs,
            split_k_flag=flags,
            enable_pdl=enable_pdl,
        )

    def stage(enable_pdl: bool) -> str:
        return fp8_loader.stage_for(
            hq,
            hkv,
            arch=fp8_loader.device_arch(0),
            num_rows=rows,
            num_requests=batch,
            page_size=case.page_size,
            num_sms=fp8_loader.sm_count(0),
            is_prefill=case.prefill,
            max_pages_per_request=int(lay["page_indices"].shape[1]),
            has_out_kv=False,
            quant_policy=1,
            enable_pdl=enable_pdl,
        )

    def cap(name: str) -> int:
        record = fp8_loader.MODULES[name]
        num_sms = fp8_loader.sm_count(0)
        grid = fp8_loader.launch_grid(
            record, num_rows=rows, num_requests=batch, num_kv_heads=hkv, num_sms=num_sms
        )
        return fp8_loader.cta_cap(
            record,
            arch=fp8_loader.device_arch(0),
            num_sms=num_sms,
            num_q_heads=hq,
            num_kv_heads=hkv,
            num_rows=rows,
            num_requests=batch,
            is_prefill=case.prefill,
            grid=grid,
        )

    return Problem(
        qkv,
        [oq, qs, flags, kc, vc],
        [oq0, qs0, flags0, kc0, vc0],
        call,
        stage,
        [*sources, decoy],
        cap,
    )


@dataclass(frozen=True)
class Case:
    """A problem and the build a call that asks for PDL takes per card (B200,
    GB200, B300, GB300; never a pdl build on SM90): ``True`` the plain stage's
    twin, ``False`` the plain stage, a name that pdl build.  ``cap`` is the
    ``max_ctas_per_sm`` of that launch per card (0: none)."""

    label: str
    route: str
    heads: tuple[int, int]
    q_lens: tuple[int, ...]
    ctx_lens: tuple[int, ...]
    pdl: dict[str, bool | str]
    page_size: int = 64
    prefill: bool = False
    seed: int = 0
    cap: dict[str, int] = field(default_factory=dict)

    def problem(self) -> Problem:
        return _bf16_problem(self) if self.route == "bf16" else _fp8_problem(self)


_CARDS = ("b200", "gb200", "b300", "gb300")
# The BF16 8/1 pdl builds whose SM100 binding takes the CTA cap (the prefill
# builds: two preload rounds, 256-bit loads, with and without the pre-rotation sum
# of squares), and the card of each (architecture, SM count).
_BF16_CAPPED = (
    "hq8_hkv1_lookup_rounds2_wide_f32_loads1_pdl",
    "hq8_hkv1_lookup_rounds2_wide_f32_loads1_pre_rot_ss1_pdl",
)
_BF16_CARDS = {
    ("sm_100a", 148): "b200",
    ("sm_100a", 152): "gb200",
    ("sm_103a", 148): "b300",
    ("sm_103a", 152): "gb300",
}
_ON = dict.fromkeys(_CARDS, True)
_OFF = dict.fromkeys(_CARDS, False)
# The BF16 single-KV-head decode stage with one clearing unit per warp, and the
# FP8 prefetching stages.
_BF16_U1 = "hq8_hkv1_vsub3_d_lookup_rounds0_single_weight1_pdl"
_ER2PP = "fp8_e4m3_early_rt21_page_prefetch1_clear_tie1_pdl"
# max_ctas_per_sm of the BF16 8/1 launches per card: 8 x 16, 4 x 64 and 32 x 8
# prefill rows, 256 decode requests, and 1 x 128 rows of a capped build that
# launch without a cap after the capped calls.
_BF16_CAPS: dict[str, dict[str, int]] = {
    "b4q64": {"b200": 2, "gb200": 0, "b300": 0, "gb300": 0},
    "b8q16": {"b200": 0, "gb200": 1, "b300": 0, "gb300": 0},
    "b32q8": {"b200": 0, "gb200": 0, "b300": 0, "gb300": 0},
    "b256": {"b200": 0, "gb200": 0, "b300": 0, "gb300": 0},
    "b256p16": {"b200": 0, "gb200": 0, "b300": 0, "gb300": 0},
    "b1q128": {"b200": 0, "gb200": 0, "b300": 0, "gb300": 0},
}
CASES = [
    Case("bf16_decode_8x1_b32", "bf16", (8, 1), (1,) * 32, (2048,) * 32, _ON, seed=1),
    Case("bf16_decode_64x8_b32", "bf16", (64, 8), (1,) * 32, (2048,) * 32, _ON, seed=2),
    Case(
        "bf16_prefill_8x1_b4q64",
        "bf16",
        (8, 1),
        (64,) * 4,
        (500,) * 4,
        _ON,
        seed=3,
        cap=_BF16_CAPS["b4q64"],
    ),
    Case(
        "bf16_prefill_8x1_b8q16",
        "bf16",
        (8, 1),
        (16,) * 8,
        (2048,) * 8,
        _ON,
        seed=21,
        cap=_BF16_CAPS["b8q16"],
    ),
    Case(
        "bf16_prefill_8x1_b32q8",
        "bf16",
        (8, 1),
        (8,) * 32,
        (2048,) * 32,
        _ON,
        seed=22,
        cap=_BF16_CAPS["b32q8"],
    ),
    Case(
        "bf16_decode_8x1_b256",
        "bf16",
        (8, 1),
        (1,) * 256,
        (300,) * 256,
        _ON,
        seed=23,
        cap=_BF16_CAPS["b256"],
    ),
    Case(
        "bf16_decode_8x1_b256_p16",
        "bf16",
        (8, 1),
        (1,) * 256,
        (300,) * 256,
        _ON,
        page_size=16,
        seed=29,
        cap=_BF16_CAPS["b256p16"],
    ),
    Case(
        "bf16_prefill_8x1_b1q128",
        "bf16",
        (8, 1),
        (128,),
        (2048,),
        _ON,
        seed=24,
        cap=_BF16_CAPS["b1q128"],
    ),
    Case("bf16_prefill_64x8_q128", "bf16", (64, 8), (128,), (1000,), _ON, seed=4),
    Case(
        "bf16_decode_8x1_b512",
        "bf16",
        (8, 1),
        (1,) * 512,
        (300,) * 512,
        _OFF,
        seed=5,
    ),
    Case(
        "bf16_decode_8x1_b520",
        "bf16",
        (8, 1),
        (1,) * 520,
        (300,) * 520,
        dict.fromkeys(_CARDS, _BF16_U1),
        seed=20,
    ),
    Case(
        "bf16_decode_8x1_b1024",
        "bf16",
        (8, 1),
        (1,) * 1024,
        (300,) * 1024,
        _ON,
        seed=14,
    ),
    Case("bf16_prefill_64x8_q1024", "bf16", (64, 8), (1024,), (1024,), _OFF, seed=6),
    Case(
        "fp8_decode_8x1_b32",
        "fp8",
        (8, 1),
        (1,) * 32,
        (2048,) * 32,
        {**_ON, "gb300": _ER2PP},
        seed=7,
    ),
    Case(
        "fp8_decode_8x1_b32_page16",
        "fp8",
        (8, 1),
        (1,) * 32,
        (2048,) * 32,
        {"b200": _ER2PP, "gb200": _ER2PP, "b300": _ER2PP, "gb300": True},
        page_size=16,
        seed=15,
    ),
    Case("fp8_decode_64x8_b32", "fp8", (64, 8), (1,) * 32, (2048,) * 32, _ON, seed=8),
    Case(
        "fp8_prefill_8x1_b8q16",
        "fp8",
        (8, 1),
        (16,) * 8,
        (2048,) * 8,
        _ON,
        prefill=True,
        seed=9,
    ),
    Case(
        "fp8_prefill_64x8_b8q16",
        "fp8",
        (64, 8),
        (16,) * 8,
        (2048,) * 8,
        _ON,
        prefill=True,
        seed=10,
    ),
    Case(
        "fp8_decode_8x1_b160",
        "fp8",
        (8, 1),
        (1,) * 160,
        (300,) * 160,
        _ON,
        seed=11,
        cap={"b200": 3},
    ),
    Case(
        "fp8_decode_8x1_b200",
        "fp8",
        (8, 1),
        (1,) * 200,
        (300,) * 200,
        _ON,
        seed=16,
        cap=dict.fromkeys(_CARDS, 3),
    ),
    Case(
        "fp8_decode_8x1_b200_ctx4000",
        "fp8",
        (8, 1),
        (1,) * 200,
        (4000,) * 200,
        _OFF,
        seed=17,
    ),
    Case(
        "fp8_decode_8x1_b256",
        "fp8",
        (8, 1),
        (1,) * 256,
        (300,) * 256,
        _ON,
        seed=18,
        cap=dict.fromkeys(_CARDS, 4),
    ),
    Case(
        "fp8_prefill_8x1_b4q128",
        "fp8",
        (8, 1),
        (128,) * 4,
        (2048,) * 4,
        _ON,
        prefill=True,
        seed=19,
        cap=dict.fromkeys(_CARDS, 4),
    ),
    Case(
        "fp8_decode_64x8_b256", "fp8", (64, 8), (1,) * 256, (300,) * 256, _OFF, seed=12
    ),
    Case(
        "fp8_prefill_8x1_q8192",
        "fp8",
        (8, 1),
        (8192,),
        (0,),
        _ON,
        prefill=True,
        seed=13,
    ),
]
_IDS = [case.label for case in CASES]


def _card() -> str | None:
    """The PDL policy's card of device 0, ``None`` off SM100 / SM103."""
    arch = fp8_loader.device_arch(0)
    if arch not in fp8_loader.PDL_POLICY["arches"]:
        return None
    return fp8_loader.pdl_card(arch, fp8_loader.sm_count(0))


def _expected_stage(case: Case, plain: str) -> str:
    card = _card()
    expected = False if card is None else case.pdl[card]
    if expected is True:
        return plain + "_pdl"
    return plain if expected is False else expected


def _expects_pdl(case: Case) -> bool:
    _arch()
    return _card() is not None and case.pdl[_card()] is not False


def _bf16_card() -> str | None:
    """The BF16 CTA-cap card of device 0 (B200, GB200, B300 or GB300 by exact
    architecture and SM count), ``None`` on any other device."""
    return _BF16_CARDS.get((bf16_loader.device_arch(0), bf16_loader.sm_count(0)))


def _expected_cap(case: Case) -> int:
    card = _bf16_card() if case.route == "bf16" else _card()
    return 0 if card is None else case.cap.get(card, 0)


# ----------------------------------------------------------------------------------------------
# Producers


class _TriggerProducer:
    """Triggers its dependents, spins, then copies ``source`` over ``qkv``."""

    def __init__(self, module, problem: Problem) -> None:
        self.module, self.problem = module, problem
        self.source = torch.empty_like(problem.qkv)

    def load(self, generation: int) -> None:
        self.source.copy_(self.problem.sources[generation])

    def run(self) -> None:
        self.module.delayed_copy(self.problem.qkv, self.source, _SPIN_CYCLES)


class _GemmProducer:
    """The QKV projection GEMM: ``qkv = x @ w`` through cuBLAS."""

    def __init__(self, problem: Problem) -> None:
        g = torch.Generator(device="cpu").manual_seed(4242)
        rows, width = problem.qkv.shape
        self.problem = problem
        scale = _GEMM_K**-0.5
        self.w = (
            (torch.randn((_GEMM_K, width), generator=g) * scale)
            .to(torch.bfloat16)
            .to(_device())
        )
        self.xs = [
            torch.randn((rows, _GEMM_K), generator=g).to(torch.bfloat16).to(_device())
            for _ in range(_GENERATIONS)
        ]
        self.x = torch.empty_like(self.xs[0])

    def load(self, generation: int) -> None:
        self.x.copy_(self.xs[generation])

    def run(self) -> None:
        torch.matmul(self.x, self.w, out=self.problem.qkv)


def _producers(case: Case, module) -> list[tuple[str, Problem, Any]]:
    trigger = case.problem()
    gemm = case.problem()
    return [
        ("trigger", trigger, _TriggerProducer(module, trigger)),
        ("gemm", gemm, _GemmProducer(gemm)),
    ]


def _check_against_plain(problem: Problem, got: list[torch.Tensor], label: str) -> None:
    """``got`` (the PDL call's outputs) against a plain call on the ``qkv`` the
    producer left: the same bytes."""
    torch.cuda.synchronize()
    used = problem.qkv.clone()
    problem.reset()
    problem.qkv.copy_(used)
    problem.call(False)
    torch.cuda.synchronize()
    want = problem.snapshot()
    for index, (mine, ref) in enumerate(zip(got, want, strict=True)):
        assert torch.equal(mine, ref), f"{label}: output {index} differs"


def _prepare(problem: Problem, producer, generation: int) -> None:
    problem.reset()
    problem.qkv.copy_(problem.sources[-1])
    producer.load(generation)


# ----------------------------------------------------------------------------------------------
# Tests


@pytest.mark.parametrize("case", CASES, ids=_IDS)
def test_enable_pdl_takes_the_pdl_build_where_measured(case):
    _arch()
    problem = case.problem()
    plain, chosen = problem.stage(False), problem.stage(True)
    assert not plain.endswith("_pdl")
    assert chosen == _expected_stage(case, plain)
    assert problem.cap(chosen) == _expected_cap(case)


@pytest.mark.parametrize("case", CASES, ids=_IDS)
def test_eager_calls_after_a_producer_match_the_plain_launch(producer, case):
    _arch()
    for name, problem, source in _producers(case, producer):
        # The decoy changes the output: a call that read qkv before the producer
        # wrote it would not match.
        problem.reset()
        problem.qkv.copy_(problem.sources[-1])
        problem.call(False)
        torch.cuda.synchronize()
        stale = problem.snapshot()
        for generation in _EAGER_GENERATIONS:
            _prepare(problem, source, generation)
            source.run()
            problem.call(True)
            torch.cuda.synchronize()
            got = problem.snapshot()
            assert not torch.equal(problem.qkv, problem.sources[-1]), name
            if name == "trigger":
                assert torch.equal(problem.qkv, problem.sources[generation])
            assert any(
                not torch.equal(mine, ref) for mine, ref in zip(got, stale, strict=True)
            ), f"{case.label} {name}: the decoy and the producer output agree"
            _check_against_plain(problem, got, f"{case.label} {name} g{generation}")


@pytest.mark.parametrize("case", CASES, ids=_IDS)
def test_graph_replays_after_a_producer_match_the_plain_launch(producer, case):
    _arch()
    for name, problem, source in _producers(case, producer):
        stream = torch.cuda.Stream()
        torch.cuda.synchronize()
        with torch.cuda.stream(stream):
            # warm the module and the allocator on the side stream before capture
            _prepare(problem, source, 0)
            source.run()
            problem.call(True)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            source.run()
            problem.call(True)
        stream.synchronize()
        for generation in _GRAPH_GENERATIONS:
            with torch.cuda.stream(stream):
                _prepare(problem, source, generation)
                graph.replay()
            stream.synchronize()
            got = problem.snapshot()
            if name == "trigger":
                assert torch.equal(problem.qkv, problem.sources[generation])
            _check_against_plain(
                problem, got, f"{case.label} {name} replay g{generation}"
            )
        del graph


class _EdgeData(ctypes.Structure):
    """``CUgraphEdgeData`` of the driver API (CUDA 12.3 and newer)."""

    _fields_ = (
        ("from_port", ctypes.c_uint8),
        ("to_port", ctypes.c_uint8),
        ("type", ctypes.c_uint8),
        ("reserved", ctypes.c_uint8 * 5),
    )


def _graph_edges(graph_handle: int) -> list[tuple[int, int, int]]:
    """``(source node, target node, CUgraphDependencyType)`` of every edge, read
    with ``cuGraphGetEdges_v2`` of the driver library itself."""
    driver = ctypes.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
    get_edges = driver.cuGraphGetEdges_v2
    get_edges.restype = ctypes.c_int
    get_edges.argtypes = (
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(_EdgeData),
        ctypes.POINTER(ctypes.c_size_t),
    )
    count = ctypes.c_size_t(0)
    assert get_edges(graph_handle, None, None, None, ctypes.byref(count)) == 0
    total = count.value
    sources = (ctypes.c_void_p * total)()
    targets = (ctypes.c_void_p * total)()
    data = (_EdgeData * total)()
    assert get_edges(graph_handle, sources, targets, data, ctypes.byref(count)) == 0
    return [
        (int(sources[i] or 0), int(targets[i] or 0), int(data[i].type))
        for i in range(count.value)
    ]


def _kernel_graph(graph, launches=None) -> tuple[list[str], list[tuple[int, int, int]]]:
    """Kernel node names and kernel-to-kernel edges of a captured graph that has
    not been instantiated; ``launches`` (a list) receives each kernel node's
    ``(function, block threads, dynamic shared memory)``."""
    driver = pytest.importorskip("cuda.bindings.driver")

    def checked(result):
        error, *rest = result
        assert error == driver.CUresult.CUDA_SUCCESS, repr(error)
        return rest[0] if len(rest) == 1 else rest

    raw = driver.CUgraph(graph.raw_cuda_graph())
    _, count = checked(driver.cuGraphGetNodes(raw, 0))
    nodes, count = checked(driver.cuGraphGetNodes(raw, count))
    index: dict[int, int] = {}
    names = []
    for node in nodes[:count]:
        if checked(driver.cuGraphNodeGetType(node)) != (
            driver.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL
        ):
            continue
        params = checked(driver.cuGraphKernelNodeGetParams(node))
        # Copy the handle: params.func borrows storage owned by params.
        func = driver.CUfunction(int(params.func))
        if int(func) == 0 and int(params.kern) != 0:
            func = checked(driver.cuKernelGetFunction(params.kern))
        index[int(node)] = len(names)
        names.append(checked(driver.cuFuncGetName(func)).decode())
        if launches is not None:
            threads = params.blockDimX * params.blockDimY * params.blockDimZ
            launches.append((func, threads, int(params.sharedMemBytes)))
    edges = [
        (index[source], index[target], kind)
        for source, target, kind in _graph_edges(int(raw))
        if source in index and target in index
    ]
    return names, edges


@pytest.mark.parametrize("case", CASES, ids=_IDS)
def test_the_producer_edge_is_programmatic_exactly_for_the_pdl_build(producer, case):
    _arch()
    pytest.importorskip("cuda.bindings.driver")
    if not hasattr(torch.cuda.CUDAGraph, "raw_cuda_graph"):
        pytest.skip("reading graph edges requires CUDAGraph.raw_cuda_graph")
    problem = case.problem()
    source = _TriggerProducer(producer, problem)
    stream = torch.cuda.Stream()
    torch.cuda.synchronize()
    with torch.cuda.stream(stream):
        # load both builds before capture
        for enable_pdl in (False, True):
            _prepare(problem, source, 0)
            source.run()
            problem.call(enable_pdl)
    stream.synchronize()
    for enable_pdl in (False, True):
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph, stream=stream):
            source.run()
            problem.call(enable_pdl)
        stream.synchronize()
        names, edges = _kernel_graph(graph)
        del graph
        (copy_node,) = [i for i, n in enumerate(names) if "TriggerThenCopyKernel" in n]
        (edge,) = [(target, kind) for src, target, kind in edges if src == copy_node]
        assert "TriggerThenCopyKernel" not in names[edge[0]], names
        programmatic = enable_pdl and _expects_pdl(case)
        expected = _PROGRAMMATIC_EDGE if programmatic else _DEFAULT_EDGE
        assert edge[1] == expected, (names, edges, enable_pdl)


def _occupancy(func, threads: int, smem: int) -> int:
    driver = pytest.importorskip("cuda.bindings.driver")
    error, blocks = driver.cuOccupancyMaxActiveBlocksPerMultiprocessor(
        func, threads, smem
    )
    assert error == driver.CUresult.CUDA_SUCCESS, repr(error)
    return int(blocks)


@pytest.mark.parametrize("case", CASES, ids=_IDS)
def test_a_capped_launch_holds_the_kernel_to_its_cap(producer, case):
    _arch()
    pytest.importorskip("cuda.bindings.driver")
    if not hasattr(torch.cuda.CUDAGraph, "raw_cuda_graph"):
        pytest.skip("reading graph nodes requires CUDAGraph.raw_cuda_graph")
    problem = case.problem()
    cap = problem.cap(problem.stage(True))
    assert cap == _expected_cap(case)
    source = _TriggerProducer(producer, problem)
    stream = torch.cuda.Stream()
    torch.cuda.synchronize()
    with torch.cuda.stream(stream):
        _prepare(problem, source, 0)
        source.run()
        problem.call(True)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph, stream=stream):
        source.run()
        problem.call(True)
    stream.synchronize()
    launches: list[tuple[Any, int, int]] = []
    names, _ = _kernel_graph(graph, launches)
    del graph
    ((func, threads, smem),) = [
        launch
        for name, launch in zip(names, launches, strict=True)
        if "TriggerThenCopyKernel" not in name
    ]
    if cap == 0:
        assert smem == 0
        return
    unbounded = _occupancy(func, threads, 0)
    if case.route == "bf16":
        # a BF16 cap is a change of the launch: the kernel holds more CTAs per SM
        # without it
        assert unbounded > cap, (unbounded, cap)
    if unbounded <= cap:
        assert smem == 0, (unbounded, cap)
        return
    # The smallest dynamic shared memory, in 16-byte steps, that holds the
    # kernel to the cap.
    assert _occupancy(func, threads, smem) <= cap < _occupancy(func, threads, smem - 16)


def test_the_first_capped_call_may_be_inside_graph_capture(producer):
    """A fresh host thread has no cached CTA-cap bytes: its first capped call
    queries the occupancy and raises the kernel's dynamic shared-memory limit
    inside the capture, and the replays still match the plain launch."""
    _arch()
    capped = [c for c in CASES if c.route == "bf16" and _expected_cap(c) > 0]
    if not capped:
        pytest.skip(
            f"no BF16 case launches with a CTA cap on this GPU ({_bf16_card()})"
        )
    case = capped[0]
    problem = case.problem()
    assert problem.cap(problem.stage(True)) == _expected_cap(case)
    source = _TriggerProducer(producer, problem)
    _prepare(problem, source, 0)
    torch.cuda.synchronize()
    failures: list[BaseException] = []

    def capture_and_replay() -> None:
        try:
            torch.cuda.set_device(_device())
            stream = torch.cuda.Stream()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                source.run()
                problem.call(True)
            stream.synchronize()
            for generation in _GRAPH_GENERATIONS:
                with torch.cuda.stream(stream):
                    _prepare(problem, source, generation)
                    graph.replay()
                stream.synchronize()
                got = problem.snapshot()
                _check_against_plain(
                    problem, got, f"{case.label} first capped call g{generation}"
                )
            del graph
        except BaseException as error:  # re-raised on the main thread
            failures.append(error)

    worker = threading.Thread(target=capture_and_replay)
    worker.start()
    worker.join()
    if failures:
        raise failures[0]
