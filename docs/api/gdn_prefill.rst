.. _apigdn_prefill:

flashinfer.gdn_prefill
======================

Gated Delta-Rule prefill-side kernels. ``chunk_gated_delta_rule`` is the
chunked GDN scan that initializes the recurrent state from a full prompt
before the decode loop takes over.

.. currentmodule:: flashinfer.gdn_prefill

.. autosummary::
    :toctree: ../generated

    chunk_gated_delta_rule
    GDNPrefillBackend
    gdn_prefill_supported_backends

SM90 (Hopper) chunked prefill and checkpointing routes
------------------------------------------------------

On SM90 (Hopper — e.g. H100, H200, H20), ``backend="cake_gdn"`` is unavailable
(SM100a/SM103a/SM107a only) and ``backend="cudnn"`` rejects
``checkpoint_every_n_tokens > 0``.  For checkpointed chunked-prefill serving
contracts, ``backend="flashinfer"`` provides **two** eligible native CuTe-DSL
routes, both surfaced by :func:`gdn_prefill_supported_backends` (which
enumerates stable ``flashinfer``, ``cake_gdn``, and ``cudnn`` routes only and
excludes experimental backends such as ``sm120_cute`` and ``qla_cute``):

- ``flashinfer_non_cp`` (``chunk_gated_delta_rule(..., backend="flashinfer", use_cp=False)``):
  launches ``chunk_gated_delta_rule_sm90``.
- ``flashinfer_cp`` (``chunk_gated_delta_rule(..., backend="flashinfer", use_cp=True)``):
  launches the context-parallel SM90 CuTe-DSL pipeline ``cp_delta_rule_dsl_sm90``.

With the default ``backend="auto", use_cp="auto"`` on Hopper HBM GPUs, FlashInfer
automatically selects ``cp_delta_rule_dsl_sm90`` when
``2 * num_seqs * max(num_q_heads, num_v_heads) < num_sms`` and
``chunk_gated_delta_rule_sm90`` otherwise.  Callers can pass ``use_cp=True`` or
``use_cp=False`` with ``backend="flashinfer"`` for deterministic A/B selection
or fallback across the two routes.

The SM90 CP checkpointed serving contract covers contiguous FP16/BF16 Q/K/V and
output with ``head_size == 128`` (equal-head, GQA, and GVA head ratios), FP32
``g`` and ``beta``, ``initial_state`` and ``output_state`` (FP32, BF16, FP16,
or FP8), ``state_checkpoints`` with slot-offset ``checkpoint_cu_starts``, and
any positive multiple-of-64 ``checkpoint_every_n_tokens`` (including ragged
sequences whose lengths are not multiples of 64).  Precomputed ``g`` defaults to
linear decay alpha in ``(0, 1]`` (``gate_domain="linear"``); pass
``gate_domain="log"`` when supplying negative natural-log decay values.  Paged
slot-addressing extensions (``output_state_indices``,
``checkpoint_state_indices``, ``prefix_lens``) remain non-CP only.

Cake GDN non-CP backend: host-free launch
-----------------------------------------

``chunk_gated_delta_rule(..., backend="cake_gdn")`` with ``use_cp=False`` or
``"auto"`` runs the Cake non-CP prefill kernels on SM100a/SM103a.  The route
performs no device-to-host synchronization: the sequence count and the token
count are tensor shapes, the kernel variant and the persistent grid follow an
upper bound on the longest sequence, and the kernel resolves ``cu_seqlens``
on the device at every launch (offsets are clamped into
``[0, total_seq_len]``; a non-monotonic pair is an empty sequence, a
documented no-op rather than an out-of-bounds access).

Pass the host copy of the offsets an engine already holds as
``cu_seqlens_cpu`` (keyword-only; a CPU int32/int64 tensor or a sequence of
Python ints of length ``num_seqs + 1`` -- vLLM's ``query_start_loc_cpu``, the
prefix sums of SGLang's ``extend_seq_lens_cpu``).  The route then validates
the offsets on the host before any launch and uses the exact longest sequence
to pick the kernel and grid.  Without it, ``max_seqlen`` (or
``total_seq_len``) is the bound; a loose bound is always correct and only
affects the grid size and whether the stateless single-chunk kernel is
eligible.  Other backends ignore ``cu_seqlens_cpu``.

Int32 ``cu_seqlens`` / ``state_indices`` / ``checkpoint_cu_starts`` reach the
kernel as is; int64 metadata is cast on the stream at every call.  Nothing is
cached by tensor identity, so a metadata buffer rewritten in place is always
read live.  CUDA Graph capture needs no eager warm-up call for the same
metadata: the one-time ``nvcc`` compile and load of a kernel variant is the
only eager step, and replay reads the live buffers.  The consistency of
``checkpoint_cu_starts`` with ``cu_seqlens`` and the checkpoint interval
remains a caller precondition.  See ``csrc/gdn/cake/README.md`` ("Non-CP
prefill: host-free launch") for the full contract.

Cake GDN CP context-parallel backend
------------------------------------

Enable Cake CP explicitly with
``chunk_gated_delta_rule(..., backend="cake_gdn", use_cp=True)``.
``backend="auto"`` and ``backend="flashinfer"`` keep the existing FlashInfer
CP routing. With ``backend="cake_gdn"``, ``use_cp=False`` or ``"auto"``
continues to select the non-CP Cake backend.  On SM107a, ``"auto"`` with BF16
inputs and FP32 initial and final state raises ``CakeGDNUnsupportedError``
when the longest sequence has at least 8192 tokens and ``num_seqs * num_heads``
is at most 32, or at least 4096 tokens and at most 8: the default backend is
faster there.

The Cake GDN CP backend covers the complete legal public context-parallel input
domain on SM100a/SM103a/SM107a.  It preserves ``T precompute -> MN
precompute -> state fixup -> CP prefill`` and supports the public dtype,
head-mapping, optional gate/scale, int32/int64 cu-seqlens and state indices,
mixed or all-empty varlen batches, Q/K L2 normalization, checkpoints, output,
and arbitrary positive non-overlapping packed/indexed/in-place state strides.

On SM100a/SM103a/SM107a, the ``gdn_cp`` route uses checked-in CUDA sources for
FP16/BF16 inputs plus FP32/FP16/BF16 state and FP32 checkpoints. SM100a/SM103a
are supported with CUDA 12.8, CUDA 12.9, and CUDA 13; SM107a needs a toolkit
whose ``nvcc`` can emit ``compute_107a``. Other SM100 context-parallel DSL
routes, including FP8 state or checkpoints, require CUDA 13 and
``nvidia-cutlass-dsl[cu13]>=4.4.2``.

Internally, the public dispatcher caches the shape-specific plan and workspace
but launches the native composite directly, so API-allocated outputs and
rotating input buffers can change address without rebuilding the plan. A
fixed-address internal prepared object can use CUDA Graph replay; indexed
in-place state always stays on the direct composite so preparation cannot
advance aliased recurrent state. Invalid inputs and unsupported architectures
fail closed; explicit Cake CP requests do not fall back to another
CP implementation. The existing ``chunk_gated_delta_rule`` API
remains the only public entry point. Every TMA-backed stage passes its
descriptor through CUDA's ``__grid_constant__`` kernel-argument ABI; the
backend does not retain a process-lifetime descriptor arena.

Batch-invariant mode
--------------------

``chunk_gated_delta_rule(..., batch_invariant=True)`` runs the batch-invariant
class ``gdn.bf16.c64`` of :mod:`flashinfer.batch_invariant` for prefill, chunked
prefill, decode and multi-token steps on an fp32 state pool: every output row is
the native SM100 / SM103 / SM107 chunked prefill kernel's without context
parallelism,
so a token's decode output is bit for bit its prefill output whatever the batch.
A call with one token per sequence is a decode step; it runs a step kernel that
computes the prefill's row from rows cached since the last 64-token boundary,
and costs more than the regular decode kernels. The contract (fp32 pool
addressed by ``state_indices``, the call shapes and ``prefix_lens``, the
supported arguments, CUDA graphs) is in ``flashinfer/batch_invariant/README.md``;
``flashinfer.batch_invariant.fingerprint("chunk_gated_delta_rule")`` names the
class. Without ``initial_state`` the call is stateless (a trainer's forward
pass): whole sequences from the zero state, the same rows, no state kept and no
``grad_fn``; ``train_states`` makes that call store the state every
64-token chunk starts from, in the row layout cuDNN's GDN backward takes as
``state_checkpoints``.
