# Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
"""Latent projection preparation and execution for the Kimi-K3 TP tail."""

import ctypes
import functools
import torch


class _CuBlasLtUpAlgorithm:
    """Read legal alignment and reduction properties from opaque Lt descriptors."""

    def __init__(self, library_path):
        self._library = ctypes.CDLL(str(library_path))
        self._capability = self._library.cublasLtMatmulAlgoCapGetAttribute
        self._configuration = self._library.cublasLtMatmulAlgoConfigGetAttribute
        signature = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        for function in (self._capability, self._configuration):
            function.restype = ctypes.c_int
            function.argtypes = signature

    @staticmethod
    def _attribute(function, descriptor, attribute, value_type):
        value, written = value_type(), ctypes.c_size_t()
        status = function(
            ctypes.c_void_p(descriptor.data_ptr()),
            attribute,
            ctypes.byref(value),
            ctypes.sizeof(value),
            ctypes.byref(written),
        )
        if status != 0 or written.value != ctypes.sizeof(value):
            return None
        return value.value

    def supports(self, descriptor, *, fp32_reduction):
        from flashinfer.gemm.gemm_base import _CUBLASLT_ALGO_BYTES

        if (
            descriptor.device.type != "cpu"
            or descriptor.dtype != torch.uint8
            or not descriptor.is_contiguous()
            or descriptor.numel() != _CUBLASLT_ALGO_BYTES
        ):
            raise ValueError(
                "cuBLASLt Up requires one contiguous CPU algorithm descriptor"
            )
        # CUDA13 cublasLt.h: min-alignment caps A/B/C/D are16/17/18/19 (uint32).
        for attribute in (16, 17, 18, 19):
            alignment = self._attribute(
                self._capability, descriptor, attribute, ctypes.c_uint32
            )
            if alignment is None or not 0 < alignment <= 16:
                return False
        if fp32_reduction:
            # CUDA13 config SPLITK_NUM=2 (int32), REDUCTION_SCHEME=3 (uint32).
            split_k = self._attribute(
                self._configuration, descriptor, 2, ctypes.c_int32
            )
            scheme = self._attribute(
                self._configuration, descriptor, 3, ctypes.c_uint32
            )
            if split_k is None or scheme is None:
                return False
            # NONE=0; COMPUTE_TYPE=2 preserves FP32 Split-K intermediates.
            return split_k == 1 and scheme == 0 or split_k > 1 and scheme == 2
        return True


@functools.cache
def _up_algorithm_metadata(library_path):
    return _CuBlasLtUpAlgorithm(library_path)


def prepare_up_algos(device, rows, latent, hidden, output_dtype, workspace):
    from flashinfer.gemm.gemm_base import _CUBLASLT_ALGO_BYTES, _CUBLASLT_MAX_ALGOS
    from flashinfer.jit.gemm import gen_mm_bf16_cublaslt_module

    spec = gen_mm_bf16_cublaslt_module()
    module = spec.build_and_load()
    metadata = _up_algorithm_metadata(spec.get_library_path())
    maximum_rows = max(rows)
    activations = torch.zeros(
        (maximum_rows, latent), dtype=torch.bfloat16, device=device
    )
    weight = torch.zeros((hidden, latent), dtype=torch.bfloat16, device=device)
    output = torch.empty((maximum_rows, hidden), dtype=output_dtype, device=device)
    algorithms = torch.empty(
        _CUBLASLT_MAX_ALGOS * _CUBLASLT_ALGO_BYTES, dtype=torch.uint8, device="cpu"
    )
    handle = torch.cuda.current_blas_handle()
    selected = {}
    for count in dict.fromkeys(rows):
        current_a, current_out = activations[:count], output[:count]
        available = module.mm_bf16_cublaslt_get_algos(
            current_a, weight, None, current_out, workspace, handle, algorithms, count
        )
        descriptor = None
        for index in range(available):
            candidate = algorithms.narrow(
                0, index * _CUBLASLT_ALGO_BYTES, _CUBLASLT_ALGO_BYTES
            )
            if metadata.supports(
                candidate, fp32_reduction=output_dtype == torch.bfloat16
            ):
                descriptor = candidate.clone()
                break
        if descriptor is None:
            raise RuntimeError(
                "no aligned precision-compatible cuBLASLt Up algorithm is available"
            )
        if (
            module.mm_bf16_cublaslt_run_with_descriptor(
                current_a, weight, None, current_out, workspace, handle, descriptor
            )
            != 1
        ):
            raise RuntimeError("cuBLASLt did not use the prepared projection algorithm")
        selected[count] = descriptor
    torch.cuda.current_stream(device).synchronize()
    return module, selected


def run_up_projection(module, algorithms, activations, weight, output, workspace):
    used = module.mm_bf16_cublaslt_run_with_descriptor(
        activations,
        weight,
        None,
        output,
        workspace,
        torch.cuda.current_blas_handle(),
        algorithms[activations.shape[0]],
    )
    if used != 1:
        raise RuntimeError("cuBLASLt did not use the prepared projection algorithm")
