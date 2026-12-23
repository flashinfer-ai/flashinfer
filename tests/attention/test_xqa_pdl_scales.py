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

Programmatic dependent launch of the SM90 fp8 XQA kernel behind the kernel that
writes its device-tensor ``q_scale`` and ``kv_scale``.

With ``enable_pdl=True`` the kernel may start while the preceding kernel on the
stream still runs, so it must read device-tensor scales only after its
``griddepcontrol.wait``. The producer below releases its dependents first,
spins, and only then copies the real scales over decoys: a kernel that read the
scales early would use the decoys and write a visibly different output. A
one-thread probe launched the same way first checks that this window exists;
without it the case is skipped as inconclusive.
"""

import importlib
import math

import pytest
import torch

from flashinfer.jit import env as jit_env
from flashinfer.jit.core import gen_jit_spec, sm90a_nvcc_flags
from flashinfer.jit.utils import write_if_different
from flashinfer.utils import get_compute_capability

# About 5 ms at 2 GHz: far longer than the host needs to launch XQA behind the producer.
_SPIN_CYCLES = 10_000_000

_PRODUCER_SOURCE = r"""
#include <cuda_runtime.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>

#include <cstdint>

using tvm::ffi::TensorView;

namespace {

cudaStream_t CurrentStream(const DLDevice& device) {
  return static_cast<cudaStream_t>(TVMFFIEnvGetStream(device.device_type, device.device_id));
}

// Releases its PDL dependents at entry, spins, and only then copies `in` to `out`,
// so a dependent that reads `out` before its grid-dependency wait sees the old bytes.
__global__ void TriggerThenCopyKernel(uint4* out, const uint4* in, int64_t words,
                                      int64_t spin_cycles) {
  asm volatile("griddepcontrol.launch_dependents;");
  const int64_t start = clock64();
  while (clock64() - start < spin_cycles) {
  }
  for (int64_t i = threadIdx.x; i < words; i += blockDim.x) {
    out[i] = in[i];
  }
}

// A PDL dependent without a grid-dependency wait: it records src[0] as it finds it.
__global__ void ReadWithoutWaitKernel(const float* src, float* seen) {
  seen[0] = *reinterpret_cast<const volatile float*>(src);
}

}  // namespace

void DelayedCopy(TensorView out, TensorView in, int64_t spin_cycles) {
  TVM_FFI_ICHECK(out.device().device_type == kDLCUDA && out.IsContiguous() &&
                 in.IsContiguous())
      << "expected contiguous CUDA tensors";
  const int64_t bytes = out.numel() * out.dtype().bits / 8;
  TVM_FFI_ICHECK(bytes == in.numel() * in.dtype().bits / 8 && bytes % 16 == 0)
      << "size mismatch";
  // A single CTA releases its dependents at once and leaves every other SM free for them.
  TriggerThenCopyKernel<<<1, 32, 0, CurrentStream(out.device())>>>(
      static_cast<uint4*>(out.data_ptr()), static_cast<const uint4*>(in.data_ptr()), bytes / 16,
      spin_cycles);
  const cudaError_t status = cudaGetLastError();
  TVM_FFI_ICHECK(status == cudaSuccess) << cudaGetErrorString(status);
}

void ReadWithoutWait(TensorView src, TensorView seen) {
  TVM_FFI_ICHECK(src.device().device_type == kDLCUDA && seen.device().device_type == kDLCUDA &&
                 src.dtype().bits == 32 && seen.dtype().bits == 32)
      << "expected 32-bit CUDA tensors";
  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(1);
  config.blockDim = dim3(1);
  config.stream = CurrentStream(seen.device());
  cudaLaunchAttribute attribute;
  attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute.val.programmaticStreamSerializationAllowed = 1;
  config.attrs = &attribute;
  config.numAttrs = 1;
  const cudaError_t status =
      cudaLaunchKernelEx(&config, ReadWithoutWaitKernel, static_cast<const float*>(src.data_ptr()),
                         static_cast<float*>(seen.data_ptr()));
  TVM_FFI_ICHECK(status == cudaSuccess) << cudaGetErrorString(status);
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(delayed_copy, DelayedCopy);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(read_without_wait, ReadWithoutWait);
"""


@pytest.fixture(scope="module")
def producer():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    if get_compute_capability(torch.device("cuda"))[0] != 9:
        pytest.skip("The Hopper fp8 XQA kernel runs only on SM90")
    name = "test_xqa_pdl_scales_producer_sm90a"
    source = jit_env.FLASHINFER_GEN_SRC_DIR / name / "producer.cu"
    write_if_different(source, _PRODUCER_SOURCE)
    return gen_jit_spec(
        name, [source], extra_cuda_cflags=sm90a_nvcc_flags
    ).build_and_load()


def _pdl_window_is_open(producer, scales, decoy, real):
    """Whether a PDL dependent of the producer runs before the producer writes.

    Without that window (``CUDA_LAUNCH_BLOCKING=1``, or a driver that serializes
    PDL launches), XQA could not read the scales early even without its wait, so
    the test would have nothing to check.
    """
    seen = torch.zeros(1, device=scales.device)
    # A process's first launch of each kernel loads it (lazy module loading) and
    # does not overlap its predecessor; load both before measuring.
    producer.delayed_copy(scales, scales.clone(), 0)
    producer.read_without_wait(scales, seen)
    scales.copy_(decoy)
    torch.cuda.synchronize()
    producer.delayed_copy(scales, real, _SPIN_CYCLES)
    producer.read_without_wait(scales, seen)
    torch.cuda.synchronize()
    assert torch.equal(scales, real)
    return seen.item() == decoy[0].item()


@pytest.mark.parametrize("tensor_scale", ["q_scale", "kv_scale"])
@pytest.mark.parametrize(
    "q_seq_len,head_grp_size",
    [
        (1, 8),  # ordinary decode
        (4, 16),  # speculative decode, q_seq_len * head_grp_size > 32
    ],
)
def test_xqa_sm90_pdl_reads_device_scales_after_acquire(
    producer, monkeypatch, q_seq_len, head_grp_size, tensor_scale
):
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(0)
    batch_size, num_kv_heads, head_dim, page_size, seq_len = 4, 2, 128, 64, 1000
    num_q_heads = num_kv_heads * head_grp_size
    pages_per_seq = math.ceil(seq_len / page_size)
    num_pages = batch_size * pages_per_seq

    def fp8_cache():
        return torch.randn(
            num_pages, page_size, num_kv_heads, head_dim, device=device, generator=gen
        ).to(torch.float8_e4m3fn)

    k_cache, v_cache = fp8_cache(), fp8_cache()
    page_table = (
        torch.randperm(num_pages, device=device, generator=gen)
        .to(torch.int32)
        .view(batch_size, pages_per_seq)
    )
    seq_lens = torch.full((batch_size, 1), seq_len, dtype=torch.uint32, device=device)
    q_shape = (batch_size, 1) + ((q_seq_len,) if q_seq_len > 1 else ())
    q = torch.randn(*q_shape, num_q_heads, head_dim, device=device, generator=gen).to(
        torch.bfloat16
    )
    output = torch.empty_like(q)
    mask = None
    if q_seq_len > 1:
        # Causal draft mask: row r sees draft tokens 0..r (one 32-bit word per row).
        rows = torch.tensor(
            [(1 << (r + 1)) - 1 for r in range(q_seq_len)], dtype=torch.int32
        )
        mask = (
            rows.view(torch.uint16)
            .view(1, q_seq_len, 2)
            .repeat(batch_size, 1, 1)
            .to(device)
        )
    workspace = torch.zeros(256 << 20, dtype=torch.uint8, device=device)
    semaphores = torch.zeros(1024, dtype=torch.uint32, device=device)

    # One device-tensor scale (the other stays a float), padded to the producer's
    # 16-byte words; the kernel reads element 0.
    real, decoy = {"q_scale": (0.5, 2.0), "kv_scale": (1.5, 0.25)}[tensor_scale]
    real = torch.tensor([real, 0.0, 0.0, 0.0], device=device)
    decoy = torch.tensor([decoy, 0.0, 0.0, 0.0], device=device)
    scales = torch.empty(4, device=device)
    scale_args = {"q_scale": 1.0, "kv_scale": 1.0, tensor_scale: scales[0:1]}

    # flashinfer re-exports the xqa function under the module's name, so import the module itself.
    xqa_api = importlib.import_module("flashinfer.xqa")
    dispatches = []
    get_module = xqa_api.get_xqa_module

    def recording_get_module(*args, **kwargs):
        module = get_module(*args, **kwargs)

        def recording_xqa(run_sm90_fp8_mha, *a, **kw):
            dispatches.append(run_sm90_fp8_mha)
            return module.xqa(run_sm90_fp8_mha, *a, **kw)

        return type("RecordingModule", (), {"xqa": staticmethod(recording_xqa)})

    monkeypatch.setattr(xqa_api, "get_xqa_module", recording_get_module)

    def run(enable_pdl):
        xqa_api.xqa(
            q,
            k_cache,
            v_cache,
            page_table,
            seq_lens,
            output,
            workspace,
            semaphores,
            num_kv_heads,
            page_size,
            **scale_args,
            enable_pdl=enable_pdl,
            q_seq_len=q_seq_len,
            mask=mask,
        )
        return output

    scales.copy_(real)
    expected = run(False).clone()
    scales.copy_(decoy)
    with_decoys = run(False).clone()
    # The decoys must change the output, or an early read would go unnoticed.
    assert (with_decoys.float() - expected.float()).abs().max() > 0.1

    if not _pdl_window_is_open(producer, scales, decoy, real):
        pytest.skip("PDL dependents do not overlap their predecessor on this setup")
    for _ in range(3):
        scales.copy_(decoy)
        output.zero_()
        torch.cuda.synchronize()
        producer.delayed_copy(scales, real, _SPIN_CYCLES)
        run(True)
        torch.cuda.synchronize()
        torch.testing.assert_close(output, expected, rtol=1e-2, atol=1e-2)

    assert dispatches and all(dispatches), "expected the Hopper fp8 kernel"
