.. _apirope:

flashinfer.rope
===============

Kernels for applying rotary embeddings.

.. currentmodule:: flashinfer.rope

.. autosummary::
    :toctree: ../generated

    apply_rope_inplace
    apply_llama31_rope_inplace
    apply_rope
    apply_llama31_rope
    apply_rope_pos_ids
    apply_rope_pos_ids_inplace
    apply_llama31_rope_pos_ids
    apply_llama31_rope_pos_ids_inplace
    apply_rope_with_cos_sin_cache
    apply_rope_with_cos_sin_cache_inplace
    rope_quantize_fp8
    qk_rmsnorm_rope_append_paged_kv_cache
    rope_quantize_fp8_append_paged_kv_cache
    mla_rope_quantize_fp8

Fused QK RMSNorm and RoPE
-------------------------

.. currentmodule:: flashinfer.fused_qk_norm_rope

.. autosummary::
    :toctree: ../generated

    fused_qk_norm_rope
