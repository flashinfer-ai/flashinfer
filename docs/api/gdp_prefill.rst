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
three on SM100 / SM103 / SM107) with the same argument contract.

Packed prefill on SM100
-----------------------

Set ``FLASHINFER_GDP_PACKED_SCAN=1`` before importing FlashInfer to opt into
a different Cake schedule on 152-SM SM100 GPUs. The default is off. This
changes work placement within Cake, including calls selected by ``auto``.
It uses the existing BF16 tensor-core programs and FP32 recurrence. Floating
point results can differ because segment boundaries and reduction order change.

This path needs dense, disjoint FP32 initial and final states, BF16 inputs,
explicit gates and beta, int32 device offsets and their CPU copy. It covers
10, 20, 40 or 80 heads with up to 15 one-token sequences followed by 8192,
16384 or 32768 tokens or a tail filling the batch to 65536 tokens. Two long
sequences of 36864 and 28672 tokens are supported for 10 and 20 heads.
For 40 heads, intermediate tail lengths from 8192 to 32768 are also
supported. Checkpointed calls and other layouts use the existing planners.

The packed split shares work across neighboring heads. A GPU probe reads
the current gates on every replay. The probe samples four strips in
each of 16 windows for long 10-head tails and 65536-token 40-head batches.
Single 40-head sequences from 8192 through 32768 tokens also use this
probe when Cake has no registered correction layout. Registered and mixed
40-head calls in this range keep the native eight-window probe.
A sustained run of slow decay on one head favors
parallel state correction to avoid recovering the same history at many
split boundaries. The planner reuses a matching native correction layout
when available. For a 65536-token batch with 40 heads, a slow prefix
or intermittent decay can instead use three pieces per head.
Sampling can miss short changes in decay. Some batches run slower,
particularly short 10-head tails preceded by many one-token sequences.
Changing sequence lengths requires recapture as usual.

Both branches reserve workspace even when the probe selects the split.
For 40 heads, correction alone needs about 472 MiB at 8192 tokens,
938 MiB at 16384, up to 1.83 GiB at 32768 and 3.58 GiB at 65536 per live
captured call. For 10 heads at 65536 it needs about 933 MiB. Eager packed
calls return correction buffers to the PyTorch allocator after launch.
The allocator may keep the memory reserved for reuse. Graph captures keep
their own workspace for replay. Check available memory and benchmark the
intended batch and decay distribution before enabling this option.

.. currentmodule:: flashinfer.gdp_prefill

.. autosummary::
    :toctree: ../generated

    chunk_gated_delta_product

Intermediate states for prefix caching
--------------------------------------

The checkpoint interval counts Householder updates. For three updates per
token, the following call saves an FP32 state after every 64 real tokens.
For a single sequence with at least 64 tokens, ``states[0:1]`` can serve as
the initial state for a call starting at token 64.

.. code-block:: python

    output, final, states = chunk_gated_delta_product(
        q, k, v, g, beta, num_householder=3, backend="cake",
        cu_seqlens=cu_seqlens, cu_seqlens_cpu=cu_seqlens_cpu,
        output_final_state=True, checkpoint_every_n_tokens=192,
        checkpoint_after_block=True, checkpoint_dtype=torch.float32,
    )

Each sequence starts its own interval count. For lengths 63, 65 and 128
the first three rows hold states at token 64 of the second sequence and
tokens 64 and 128 of the third. The fourth allocated row is unused.
Pass ``state_checkpoints`` to reuse a buffer. Cake uses its dense FP32
split program on SM100, SM103 and SM107 for checkpointed prefill.
Auto dispatch uses cuDNN for indexed state pools or low-precision state
when checkpoints are requested.

For one 40-head sequence of 8,192 to 262,144 tokens on a 148-SM SM100,
152-SM SM103 or 212-SM SM107 device, the configuration above can use a
parallel scan.
The GPU selects the path on each graph replay. With slow decay, Cake
computes the incoming state for each piece and then processes the pieces
in parallel. Starting at 16,384 tokens, if only one head decays slowly
and the other heads decay quickly in all sampled windows, the GPU can
scan that head alone and run the regular split for the others.
The scan uses the unwritten part of the checkpoint buffer
as temporary storage. A buffer starting at an address that is not
128-byte aligned uses the regular split kernel.

Decode and MTP verification (Cake, SM8x / SM90 / SM100 / SM103 / SM107)
-----------------------------------------------------------------------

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
SM8x runs one FlashInfer kernel for an FP32 pool and ``T <= 16``.

.. currentmodule:: flashinfer.cake_gdp

.. autosummary::
    :toctree: ../generated

    cake_gated_delta_product_mtp
