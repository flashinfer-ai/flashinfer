.. _apigdp_prefill:

flashinfer.gdp_prefill
======================

Gated DeltaProduct prefill. ``chunk_gated_delta_product`` is the chunked GDP
scan: GDN with ``num_householder`` beta-gated Householder updates per token
instead of one, on an expanded k/v/beta sub-token timeline.

``backend="auto"`` selects the Cake GDP prefill backend on SM100 and SM103 when
``cu_seqlens_cpu`` is provided and the call matches Cake's qualified Blackwell
contract (BF16, K=128, V=64, ``num_householder=3``, equal Q/K/V head counts,
dense or ``state_indices`` FP32/BF16 state, with or without
``use_qk_l2norm_in_kernel``).  Other ``backend="auto"`` calls and
``backend="cudnn"`` run cuDNN's fused SM100 linear-attention engine
(:func:`flashinfer.cudnn.cudnn_chunk_gated_delta_product`); it needs an
SM100-family device and cudnn-frontend 1.28+ with the ``cutedsl`` extra, and
declines anything else it cannot serve.  ``backend="cake"`` runs the Cake GDP
prefill kernel (K=128, V=64; one to four Householder steps per token on SM90,
three on SM100 / SM103) with the same argument contract.

.. currentmodule:: flashinfer.gdp_prefill

.. autosummary::
    :toctree: ../generated

    chunk_gated_delta_product

Decode and MTP verification (Cake, SM90 / SM100 / SM103 / SM107)
----------------------------------------------------------------

Gated DeltaProduct decode and multi-token (MTP) verification:
K=128, V=64, one to four Householder steps per token, over an FP32
pretranspose state pool with indexed read / write / per-token snapshot slots.
The pool may be FP16: the recurrence stays FP32, and every store rounds to
FP16, to nearest even or stochastically with a ``rand_seed`` (Philox random
bits; the hardware ``cvt.rs`` on SM100 / SM103 / SM107, the same rounding in
integer arithmetic on SM90).
An optional ``lower_bound`` clamps the per-token log decay from below,
``alpha_t = exp(max(-exp(A_log) * softplus(a_t + dt_bias), lower_bound))``.
One fused kernel per call; the docstring states the input contracts.

.. currentmodule:: flashinfer.cake_gdp

.. autosummary::
    :toctree: ../generated

    cake_gated_delta_product_mtp
