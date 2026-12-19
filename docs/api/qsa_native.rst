.. _apiqsa_native:

flashinfer.qsa_native
=====================

Native QSA kernels for compute capabilities 7.5 through 9.x, identified by
``qsa_native_arch_supported``. Float16 and FP8 E4M3 inputs use tensor-core
MMA on every supported device. Bfloat16 inputs, outputs and gates require
native bfloat16 support (compute capability 8.0 or newer) and are
rejected on older supported devices, which handle float16 and FP8 E4M3 formats
only. The kernels cover capabilities without a dedicated QSA implementation
for the requested contract, and are exposed through
:func:`flashinfer.sparse.qsa_sparse_paged_attention`.

The sparse paged attention kernel computes gated GQA attention over FP8 E4M3,
float16 or bfloat16 paged KV caches with float16, bfloat16 or FP8 E4M3 queries
and matching float16/bfloat16 gate/output; bfloat16 formats require compute
capability 8.0 or newer. Float8 E4M3 may be combined with float16 or
bfloat16, but float16 and bfloat16 inputs cannot be mixed within a call. Its
``logical_indices`` is int32
``[rows, selection_width + 1]`` whose last column holds each row's valid token
count. ``out`` defaults to the gate dtype. The paged MQA indexer logits kernels
compute ``sum_h relu(q . k)`` for decode and packed prefill over a float16 or
bfloat16 paged KV cache with float16, bfloat16 or FP8 E4M3 queries; FP8 E4M3
may combine with either cache dtype, float16 and bfloat16 cannot be mixed, and
bfloat16 formats require compute capability 8.0 or newer. Writable outputs
(``out`` and ``logits``) must not have internally overlapping elements or
overlap any input tensor.

Supported devices are identified by ``qsa_native_arch_supported``; newer
capabilities keep FlashInfer's dedicated QSA implementations and are rejected
here. Calls on unsupported devices raise ``RuntimeError``. Call :func:`warmup_qsa_native` to compile and
load the module before CUDA graph capture. It does not pre-run per-shape
launches; split-K scratch is allocated on each launch, so run each shape once
eagerly before capturing graphs.

.. currentmodule:: flashinfer.qsa_native

.. autosummary::
    :toctree: ../generated

    qsa_sparse_paged_attention
    qsa_paged_mqa_logits
    qsa_paged_mqa_prefill_logits
    warmup_qsa_native
    get_qsa_native_module
