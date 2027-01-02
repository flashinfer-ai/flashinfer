.. _apidiffusionops:

flashinfer.diffusion_ops
========================

Fused operators for diffusion-transformer inference.

.. currentmodule:: flashinfer.diffusion_ops

.. autosummary::
    :toctree: ../generated

    minimax_h3_bf16_pre_attention
    minimax_h3_fp8_pre_attention
    minimax_h3_nvfp4_pre_attention
    quantize_minimax_h3_qkv_weight_fp8
    quantize_minimax_h3_qkv_weight_nvfp4
    minimax_h3_fp8_out_proj
    minimax_h3_nvfp4_out_proj
    quantize_minimax_h3_o_weight_fp8
    quantize_minimax_h3_o_weight_nvfp4
    minimax_h3_sm120_varlen_attention_fp8
    minimax_h3_sm120_varlen_attention_nvfp4
    minimax_h3_sm120_varlen_attention_nvfp4_nodelta
    minimax_h3_fc1_swiglu_fp8
    prepare_minimax_h3_fc1_weight_fp8
    minimax_h3_mlp_fp8_sm120
    minimax_h3_mlp_nvfp4_sm120
    prepare_minimax_h3_fc2_weight_fp8
    prepare_minimax_h3_fc2_weight_nvfp4_sm120
    fused_qk_rmsnorm_rope
    fused_dit_residual_layernorm_scale_shift
    fused_dit_gate_residual_layernorm_scale_shift
    fused_dit_gate_residual_layernorm_gamma_beta
    sol_attn2
    sol_attn2_apply_sinks

Experimental Sol-Attn2 for MAGI-2
----------------------------------

Calling :func:`sol_attn2` explicitly opts in to a JIT-only, inference-only
backend. It includes four-bit QKV packing, routing, attention, normalization,
and optional learned sinks. It does not load a separate Sol-Attn2 package.
Use a FlashInfer nightly wheel or a source installation that includes the
experimental CUDA sources. JIT compilation requires PyTorch with a matching
CUDA toolchain, a host compiler and Ninja. Warm up on the target device
before capturing a CUDA graph.

The API consumes one local GQA shard after RoPE and the input all-to-all.
The caller owns both collectives. Here is an example for SM103a with 227,250
valid rows and six padding rows. Use the model's actual logits in place of
the example sinks.

.. code-block:: python

    import torch
    from flashinfer.diffusion_ops import sol_attn2

    packed = torch.randn(227256, 10, 128, device="cuda", dtype=torch.bfloat16)
    q, k, v = packed[:227250].split((8, 1, 1), dim=1)
    sinks = torch.zeros(8, device="cuda", dtype=torch.float32)
    out = sol_attn2(q, k, v, prefix=450, beta=0.85,
                    sinks=sinks, padded_tokens=227256)
    assert out.shape == (227256, 8, 128)

* Pass unpadded BF16 inputs in original token order. Contiguous inputs and
  the split views above are accepted. Keep one KV head per eight queries.
  Each tensor must be 16-byte aligned on the same CUDA device.
* The final ``prefix`` tokens move to the front inside the packer. The forced
  region rounds up to a 64-token block. With ``prefix=T`` all blocks use
  token-level four-bit attention (Dense4). This is distinct from BF16 dense.
* Optional FP32 sink logits contribute zero values and additional softmax
  mass. The kernel adds that mass once, undoes the rotation, and zeros the
  output tail. Send the result directly to the output all-to-all.
* ``return_state=True`` returns an additional pre-sink state in rotated
  order. Its routing bitset and FP32 normalization tensors share storage.
  Restore log mass with ``(state.denominator.log() + state.basis * math.log(2)).roll(-prefix, 1)``.
  The returned denominator is in softmax mass units. In the pinned Sana
  core a unit probability has code 7 (E2M1 value 6) at scale 3/64.
  The resulting 9/32 factor cancels when normalizing attention but must be
  removed before mixing in a learned sink. This API already removes it.
  Use :func:`sol_attn2_apply_sinks` only with a separate provider returning
  normalized, rotated, pre-sink output. When passing the raw denominator
  from Sana b7eae64b to this separate helper, multiply it by 32/9 first.
  Do not apply this conversion to the state returned by :func:`sol_attn2`.
* A partial group of 256 key centers uses zero-filled entries in the
  initial row maximum, matching the pinned upstream implementation.
  When all valid scores are sufficiently negative the four-bit probabilities
  can round to zero. The row then has zero output and denominator, with
  log mass equal to negative infinity.
* SM103a uses ``fp4_format="int4"``. SM107a requires the explicit experimental
  ``fp4_format="e2m1"`` port and a toolkit supporting that target. Its QKV
  codebook differs. Compare against a matched E2M1 baseline on that device.

Sparse4 microbenchmark
~~~~~~~~~~~~~~~~~~~~~~

Run a single shard locally, or launch eight ranks with one GPU per process
for a 64-query-head, eight-KV-head Ulysses benchmark. The latter times
packing, both NCCL all-to-all exchanges, local attention and output layout
restoration. Both the QKV send buffer and the contiguous output are
constructed with CuTe DSL. These kernels use 128-bit transfers with 64-bit
element offsets. The independent sink helper and the reference benchmark's
final BF16 scaling also use CuTe DSL. The native sparse attention core uses
CUDA C++ with inline PTX and includes its own sink epilogue. Only the
benchmark requires torch.distributed.

.. code-block:: bash

    export SINKS_JSON=/path/to/magi2-sinks.json
    python benchmarks/bench_sol_attn2.py
    python benchmarks/bench_sol_attn2.py --compare-upstream
    python benchmarks/bench_sol_attn2.py --compare-upstream --no-sinks
    torchrun --standalone --nproc-per-node=8 benchmarks/bench_sol_attn2.py --compare-upstream
    python benchmarks/bench_sol_attn2.py --compare-upstream --sweep
    torchrun --standalone --nproc-per-node=8 benchmarks/bench_sol_attn2.py --compare-upstream --sweep

Use ``--sweep`` instead of ``--tokens`` for the eight MAGI-2 lengths from
`FlashInfer #11630 <https://github.com/flashinfer-ai/flashinfer/pull/11630>`_.
These are 25,296, 46,968, 93,800, 183,976, 227,256, 364,320, 544,664 and
678,120 valid tokens. The single-size default remains 227,250 valid tokens
padded to 227,256. Each size is checked and timed separately. After all
eight finish, ``SPARSE4_GM`` reports geometric mean times and, for a paired
comparison, the unweighted geometric mean of reference / candidate latency
ratios. The output also counts wins and speedups of at least 2x. Run each
device type, rank count and sink configuration separately.

For the optional SM103a comparison, put the sparse_backends directory from
`Sana b7eae64b <https://github.com/NVlabs/Sana/tree/b7eae64b10f32fb0195670614f4c2db525247d27/techniques/sparse_backends>`_
on the import path. The benchmark checks the reference saved-state kernel
hash. SM107a requires an explicitly matched reference port and
``--fp4-format e2m1 --compare-e2m1-port``. Report those results separately.

The default shape uses 227,250 valid tokens, 450 suffix tokens and beta 0.85.
By default the benchmark reads a JSON array of 64 learned model logits
from the file named by ``SINKS_JSON``. Pass ``--sinks-json PATH`` to override
the file or ``--no-sinks`` to run without it. A single shard uses the first
eight. The reference expands KV and uses a row-scaling kernel after the
attention call. The benchmark converts the sink logits to the reference
grid before timing. With ``--no-sinks``,
the timed reference uses its deployment kernel without saved state.

Before timing a comparison, check the raw attention output, route words,
basis and denominator in the same units. Also check the final output, zero
padding and agreement between eager execution and graph replay. Any differing
byte fails the comparison. Report the number of selected K64 blocks alongside
each rank's total, including the partially filled last block.

CUDA events time warm-cache graph replays, with no cache flush. The first
three eager calls and five replay pairs per order are excluded. Each variant's
latency is the geometric mean of the AB and BA medians, using the slowest rank
per sample. One JSON record includes individual times. Dense-equivalent
throughput uses four times the squared valid length times eight heads times
128 channels per GPU. It counts work skipped by sparse routing and cannot
be used to infer Tensor Core utilization.
