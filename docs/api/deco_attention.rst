.. _apidecoattention:

flashinfer.deco_attention
=========================

DeCo attention: dense non-causal attention ``softmax(q k^T / sqrt(128)) v`` for BF16 ``[B, S, H, 128]`` inputs,
computed with an NVFP4 QK whose quantization error is compensated by low-rank channels, and an FP8 or NVFP4 PV.

The kernels are DeCo-Attention (arXiv 2611.32035) from
`TensorRT-LLM <https://github.com/NVIDIA/TensorRT-LLM>`_, vendored unchanged under
``flashinfer/cute_dsl/attention/deco_attention`` (see its ``PROVENANCE.md``). They run on SM100, SM103, SM107 and
SM120 GPUs with ``nvidia-cutlass-dsl >= 4.8.0``; other GPUs raise ``NotImplementedError``.

``backend="auto"`` selects an implementation; it is the only accepted value for now.

.. currentmodule:: flashinfer

.. autosummary::
  :toctree: ../generated

  deco_attention
  deco_attention_workspace_size
  deco_attention_prepare
  deco_attention_run
  DecoAttentionOperands
