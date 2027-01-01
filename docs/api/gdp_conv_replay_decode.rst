.. _apigdp_conv_replay_decode:

flashinfer.gdp_conv_replay_decode
=================================

Gated DeltaProduct (GDP) speculative-decode replay. ``gdp_conv_replay`` runs one
decode step of a GDP layer after its in_proj GEMM: the causal conv of the step's
draft tokens with fused gating, then the replay recurrence on each request's
checkpoint and history buffers. It picks a fused conv + GDP kernel or a conv -> GDP
kernel pair by draft length, batch, head count and GPU (sm_100a / sm_103a). The
sizing helpers give the history slots, conv-state rows and ring_start modulus a
caller allocates, and the bytes of the optional ``workspace`` of the conv -> GDP pair.
With ``gated_norm=(z, weight, eps)`` the step also applies the layer's gated RMSNorm
(per 64-wide head, gate before the norm) to its output; ``gdp_gated_rmsnorm`` applies the
same norm, with the same kernel and bytes, to generic ``[rows, heads, 64]`` BF16 rows
(for example after prefill).

``gdp_conv_replay_materialize`` serves prefix caching, like
``flashinfer.mamba.replayssm_materialize`` for Mamba-2: it publishes a request's
state at a history position (its checkpoint replayed through the first m history
entries) and the conv window copy into another pool slot, all layers in one call.
``gdp_conv_replay_materialize_tables`` builds its per-layer pointer / stride tables.

The kernels live under ``flashinfer/gdp_conv_replay_kernels/`` (see its ``README.md`` and
``KERNELS.md``). The sections below give the contract beyond the argument list.

Contract
--------

Inputs
~~~~~~

- ``x`` and ``ab`` are views of the in_proj output rows. Token t of request r is row r*T + t; any 16-B aligned row pitch
  works, and ``ab`` must lie in the same allocation as ``x``, after its 704 H conv channels, with the same row stride.
- The conv channels are in householder-major (update-major) order V [3, H, 64] | K [3, H, 128] | Q [H, 128]: for
  update u and head h, V channels (u H + h) 64 + d and K channels 192 H + (u H + h) 128 + d. A layer whose in_proj
  weight and conv1d weight keep this order needs no permutation. The gate logits follow as b [3, H] (update u, head h
  at column u H + h), then a [H].
- ``gate_params`` = (A_log; dt_bias), FP32 [2, H]: stack them once at load time.

Replay state and pools
~~~~~~~~~~~~~~~~~~~~~~

- Per pool slot: the checkpoint [H, 64, 128] (V x K; FP16, BF16 or FP32), the FP16 K history buffer (normalized
  keys), the FP16 U history buffer and the FP32 g history buffer (cumulative log decay): [H, 2, S, 3, 128],
  [H, 2, S, 3, 64] and [H, 2, S] banked (two banks of S slots), [H, R, 3, 128], [H, R, 3, 64] and [H, R] canonical.
  S or R >= ``hist_slots(T, hist_layout)``; it is read from the allocation and compiled in. The history buffers need no
  initialization, zeroing or copying: with hist_len = 0 nothing is read from them.
- **Pool layouts**: every pool tensor (``conv_state``, ``state``, ``k_hist``, ``u_hist``, ``g_hist``) needs only each slot's block
  dense in its shape (``t[0].is_contiguous()``), a slot stride that is a multiple of 16 B and at least the block, and a
  16-B aligned base; strides may differ per tensor (a banked buffer's dense slot block keeps its two banks adjacent,
  bank stride = S x the slot stride, which the op checks). The op therefore runs zero-copy on views of framework pools,
  such as vLLM's paged mamba cache or TRT-LLM's ``[layers, blocks, ssm | conv]`` pool. The pool's slot count can change at
  run time (e.g. a reallocated KV cache) without recompiling; inner dims and slot strides are compile-time constants (a
  stride change recompiles once). Slot offsets are 64-bit; batch tensors switch their large offsets to 64 bits when a
  tensor spans 2^31 or more elements.

Conv state
~~~~~~~~~~

The conv state is a token-major ring of R_c rows (minimum T + 2, maximum 12) of 704 H BF16 conv inputs per line (row =
token position mod R_c, channels contiguous). The step's token t is at position ring_start + hist_len + 3 + t, its taps
at positions ring_start + hist_len + i, i = 0..2; the op computes the positions itself and writes the step's n conv
inputs in place.
The ring never shifts. R_c >= T + 2 keeps the next step's 3 taps alive for any accepted count c >= 1. ring_start wraps
at M = ``ring_start_modulus(R, R_c, hist_layout)``, a multiple of R_c, so the conv position stays continuous across
flushes.

History layout
~~~~~~~~~~~~~~

The K / U / g history buffers hold each request's replay history (hist_len = P entries) and receive the step's appends
(valid_len = n tokens). With b = ring_start[r] and k = ``hist_bank[r]``:

.. list-table::
   :header-rows: 1

   * - layout
     - shapes (K / U / g)
     - minimum S or R, ``hist_slots(T, layout)`` (maximum: the T8 size)
     - history entry t < P
     - append slot of token t < n
     - ring_start wraps at
   * - ``"banked"`` (default)
     - [pool, H, 2, S, 3, 128] / [pool, H, 2, S, 3, 64] / [pool, H, 2, S]
     - S = 8 + T per bank: 16 at T8, 12 at T4, 9 at T1
     - bank k, slot t
     - flush step: bank 1 - k, slot t; else bank k, slot P + t
     - R_c
   * - ``"canonical"``
     - [pool, H, R, 3, 128] / [pool, H, R, 3, 64] / [pool, H, R]
     - R = 8 + 2T: 24 at T8, 16 at T4, 10 at T1
     - (b + t) mod R
     - (b + P + t) mod R
     - lcm(R, R_c)

- A step flushes iff hist_len >= flush_min (at most 9), so hist_len <= 8 + T at step start: canonical needs the P
  history slots and the T appended ones distinct (8 + 2T), banked needs a bank of 8 + T.
- banked takes ``hist_bank`` (int32 [B], one bank word per request, flipped by the caller on a flush step); canonical
  takes none. The op checks that the buffers' rank matches ``hist_layout`` and raises ValueError naming the expected
  shapes otherwise.
- A set of history buffers has one layout: the buffers a step writes are read by the next step's kernels, so every
  call on them (the op and ``gdp_conv_replay_materialize``) passes the same ``hist_layout``. The op checks that ``hist_bank``
  is passed iff the layout is banked; history buffers of the other layout in the same process are independent.
- Both layouts run the same arithmetic. Out, the checkpoint, the conv state and every history value are byte-identical;
  only the slots differ.
- A canonical history buffer converts to banked slots with [k, t] <- (b + t) mod R for t < P, for any k.

banked is the default because no kernel ever wraps a history index. That removes index selects and address arithmetic
from the per-item critical path. On a B200 at H80 it is faster by 0.9-2.5 us (separate pair) and 2.1-14 us (fused
kernel) per step at T8 B64-512. It costs history memory (per pool slot and head; checkpoint 16 KiB):

.. list-table::
   :header-rows: 1

   * - T
     - canonical R, checkpoint + history buffers
     - banked 2 x S, checkpoint + history buffers
     - banked over canonical
   * - 1
     - 10, 27.3 KiB
     - 2 x 9, 36.3 KiB
     - +33 %
   * - 4
     - 16, 34.1 KiB
     - 2 x 12, 43.1 KiB
     - +26 %
   * - 8
     - 24, 43.1 KiB
     - 2 x 16, 52.1 KiB
     - +21 %

**Canonical is supported and correct, but its dispatch tables are tuned only at B200 T8.** At T < 8 on B200 and on all
of B300 it runs the plans tuned for banked, with one knob changed: every canonical fused plan turns off
``fused_k_ring_addr_per_store``.

The layout does not depend on T, and M depends only on the allocations. One set of history buffers and conv-state lines
therefore serves steps of different T if it is sized for the largest T used: S or R >= ``hist_slots(T_max)`` and R_c >=
T_max + 2. Sizes: minimum ``hist_slots(T)`` / T + 2, maximum the T8 sizes ``hist_slots(8)`` (banked S 16, canonical R 24)
/ ``conv_state_rows(8)`` = 12, what the largest T and flush_min need; the op rejects larger buffers (ValueError).
Buffers sized for T8 serve every T.

Metadata and the post-step update
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- ``ring_start``, ``hist_len`` and (banked) ``hist_bank`` are int32 trackers per pool slot, shared by every GDP layer (all
  layers see the same accepted counts). ``ring_start`` marks history entry 0: the conv ring uses it modulo R_c, and the
  canonical history buffer modulo R. The caller wraps it at ``ring_start_modulus`` (R_c banked, lcm(R, R_c) canonical),
  so advancing it across a flush preserves both ring positions. Before the GDP layers of a step, gather them into the
  op's [B] rows (``t[state_indices]``); ``valid_len[r]`` = the tokens of request r this step (1..T). Under the PDL contract
  the gather (like every metadata write) completes before the op's PDL predecessor starts, i.e. before in_proj, not
  between in_proj and the op (Launch, PDL and host cost).
- The kernels do not update the trackers. After the last GDP layer of the step, with c = the accepted tokens of each
  request (c >= 1 for every active request) and M = ``ring_start_modulus(R, R_c, hist_layout)``, update the live rows'
  slots (``*_slots``: the per-slot tracker tensors):

  .. code-block:: python

     live = state_indices > null_block_id                # padding rows take no part
     slot, c = state_indices[live], c[live]
     ring_start, hist_len = ring_start_slots[slot], hist_len_slots[slot]
     flush = hist_len >= flush_min                       # 9 by default
     ring_start_slots[slot] = torch.where(flush, (ring_start + hist_len) % M, ring_start)
     hist_bank_slots[slot] ^= flush.int()                # banked only
     hist_len_slots[slot] = torch.where(flush, 0, hist_len) + c

  Padding rows are neither gathered for the update nor scattered back, so no slot is written for them (with the
  default null_block_id -1, ``t[-1]`` would be the last pool slot, another request's). The boolean selection
  synchronizes with the host; a captured step uses the framework's own index of its live rows instead.
- **Seed**: ``rand_seed``, an int64 [1] device tensor holding a fresh random value in [0, 2^32) every step (a BF16
  state uses all 32 bits). Under CUDA graphs, allocate it once before capture and refill it in place before each
  replay, e.g. ``rand_seed.copy_(torch.randint(0, 2**32, (1,), dtype=torch.int64, device="cuda"))``: a graph reads the
  address it captured, so a newly allocated tensor would not be seen. It selects stochastic rounding of the FP16 / BF16 checkpoint fold (``stochastic_rounding="shared_value"``);
  without it (``rand_seed=None``, the default) the fold rounds to nearest. Pass one with an FP16 / BF16 state: stochastic
  rounding keeps the many checkpoint folds of a long decode unbiased in expectation, where round to nearest can
  accumulate a systematic error. A constant or a counter correlates the rounding across steps. ``stochastic_rounding``
  only selects the mode: None (default) follows ``rand_seed``, ``"shared_value"`` requires it (with an FP16 / BF16 state;
  ValueError otherwise), ``"none"`` rounds to nearest and ignores it.
- **Distinct live slots**: the live rows' ``state_indices`` must be distinct, and so must their ``conv_state_indices``.
  Two live rows on one slot race on its checkpoint, history buffers or conv line: the results are undefined and differ
  from run to run. The op does not check this unless ``GDP_CONV_REPLAY_VALIDATE=1`` (Launch, PDL and host cost).
- **Padding rows**: a request whose ``state_indices`` value is <= ``null_block_id`` (default -1, so the negative values;
  FlashInfer's ``null_block_id`` convention) is padding: nothing is read or written for it, and its ``conv_state_indices``,
  ``ring_start``, ``hist_len`` and ``valid_len`` are not read. A framework that pads with a reserved real slot (e.g. vLLM's
  ``NULL_BLOCK_ID = 0``) passes ``null_block_id=0`` and its block ids unchanged; live rows then use slots above it. The
  value is compiled in, and every value compiles the same instructions.
- **Zero rows**: output rows of padding requests and of tokens >= valid_len are unspecified unless
  ``zero_inactive_out=True``, which stores +0 there on every path.
- **Unchecked values**: device-resident metadata is not checked (that would need a host sync): state_indices and
  conv_state_indices < pool / lines, 0 <= ring_start < M, 0 <= hist_len <= min(16, R - T) (banked: <= min(16, S)) and
  hist_len < flush_min + T_max, hist_bank in {0, 1}, and 1 <= valid_len <= T on active rows. Out-of-range values are
  undefined behaviour. Conv positions (ring_start + hist_len + 3 + t) are computed in int32 (M <= 276 at the allowed R
  and R_c).

First step after prefill
~~~~~~~~~~~~~~~~~~~~~~~~

All-zero metadata means "fresh after prefill"; the op does no prefill. A request whose prompt (L tokens) was
prefilled elsewhere starts decode with:

- ring_start = 0, hist_len = 0 and (banked) hist_bank = 0;
- rows 0, 1, 2 of its conv-state line = the conv inputs (the in_proj conv channels, in the order above) of prompt
  tokens L - 3, L - 2, L - 1, oldest first, and 0 for positions before the prompt (L < 3). This is what a token-major
  prefill conv such as ``causal_conv1d_fn`` writes. The step's conv then reads rows 0..2 and then x_0, as
  ``causal_conv1d_update`` does on its first decode step, and writes x_t to row (3 + t) mod R_c. A reused line needs
  only rows 0..2 written; its other rows are overwritten before they are read;
- ``state[slot]`` = the recurrent state after the prompt, V x K [H, 64, 128], in the state's dtype (an FP32 accumulator
  rounded once into it is fine);
- nothing in the K / U / g history buffers.

In general, with hist_len = 0 and any ring_start b in [0, M), rows (b + i) mod R_c, i = 0..2, hold the 3 taps. After the
first step the trackers follow the update above, and the conv-state line needs no further caller writes.

Reading or moving the state
~~~~~~~~~~~~~~~~~~~~~~~~~~~

``state[slot]`` is the checkpoint, not the current state, whenever hist_len > 0: the current state is the checkpoint
replayed through the history. A copy or fork of the recurrent state is therefore complete at hist_len == 0, with the
history buffers and trackers carried along, or as the replayed state ``gdp_conv_replay_materialize`` publishes (prefix
caching, below).

After prefill (hist_len == 0), a request's decode state is its conv-state rows 0..2 and its checkpoint: a handoff to
another GPU (e.g. disaggregated prefill and decode) carries those, with zeroed trackers on the receiver; the history
buffers hold nothing yet.

- Same heads per rank: a byte copy of rows 0..2 and of the checkpoint (same state dtype on both sides).
- Different heads per rank: the checkpoint splits on its H dimension. In each of the 3 conv rows, a rank's head window
  [h0, h1) is 7 contiguous channel runs: V_u at u H 64 + h0 64, K_u at 3 H 64 + u H 128 + h0 128 (u = 0..2) and Q at
  3 H 64 + 3 H 128 + h0 128, of (h1 - h0) 64 or (h1 - h0) 128 channels.

State dtypes and rounding
~~~~~~~~~~~~~~~~~~~~~~~~~

``state.dtype`` selects the checkpoint dtype (one compile per dtype; the history buffers and every other input are the
same):

- **FP16** (the intended dtype, the default numerics and the fastest): the checkpoint is the R MMA's FP16 operand as
  stored. The flush fold runs in FP32 from it and rounds to FP16 (round to nearest or stochastic).
- **BF16**: runs on the separate pair and the fused kernel, same dispatch. The R MMA has no BF16 x FP16 form, so the
  GDP converts the loaded checkpoint to FP16 in shared memory. This is exact for 2^-14 <= \|s\| < 65504, the range an
  FP16 checkpoint must stay in anyway; the stored BF16 value is never affected. The flush fold is the FP16 one,
  rounded once to BF16 (round to nearest, or stochastic with all 32 rand_seed bits). One BF16 rounding is up to 2^-8
  relative, 8x FP16's 2^-11, so a BF16 checkpoint is less precise than an FP16 one whenever the values fit FP16. It is
  also slower: the conversion sits between the checkpoint load and R, and the flush stores come from registers instead
  of a TMA store.
- **FP8 (float8_e4m3fn)**: E4M3 checkpoint codes with FP32 row scales, E4M3 K and U history. About half the replay
  state's memory of FP16. Both paths; see "FP8 state" below.
- **FP32**: correctness first, separate pair only (``fused=True`` raises NotImplementedError). The checkpoint stays in
  global memory as FP32 and is narrowed to FP16 only as R's MMA operand. The flush fold accumulates in FP32 and stores
  FP32: no state rounding, rand_seed ignored. Its history products enter the tensor-core fold as an FP16 hi / lo pair,
  so one fold is within about 5e-7 of max \|state\| of the FP64 fold, and long chains stay closer to an FP64 chain than
  with an FP16 checkpoint (the FP16 U history buffer and solve operands remain). About 2x the FP16 state's conv + GDP
  time. Not tuned.

Stochastic rounding (``"shared_value"``) uses one 32-bit random value per step (``rand_seed``) shared by every element: the
even key of a pair takes its low half-word, the odd key the high one (FP16 state: bits 0-12 and 16-28; BF16: all 32).
Philox is not supported.

FP8 state
~~~~~~~~~

A float8_e4m3fn ``state`` selects the FP8 path. The buffers change as follows (H heads, R history slots per head; banked:
the R slots as [2, S]):

.. list-table::
   :header-rows: 1

   * - Buffer
     - 16-bit state
     - float8_e4m3fn state
   * - ``state``
     - FP16 / BF16 [pool, H, 64, 128]
     - E4M3 codes [pool, H, 64, 128]
   * - ``state_scale``
     - not passed
     - FP32 [pool, H, 64], one scale per dv row: value = state_scale[row] x code
   * - ``k_hist``
     - FP16
     - E4M3 codes on the fixed grid 1/448 (code = RNE(448 x the L2-normalized row)); no scale tensor
   * - ``u_hist``
     - FP16
     - E4M3 codes
   * - ``u_scale``
     - not passed
     - FP32, u_hist's shape without the last dimension ([pool, H, R, 3] / [pool, H, 2, S, 3]), one scale per 64-value U row, 16-B aligned
   * - ``g_hist``
     - FP32
     - FP32 (unchanged)
   * - ``workspace``
     - ``workspace_bytes(T, B, H)``
     - ``workspace_bytes(T, B, H, torch.float8_e4m3fn)``: E4M3 Q codes plus an FP32 row-scale area the fixed K / Q grid leaves unused

Per request and head (banked, R = 2 (8 + T)): checkpoint 8,192 B + state_scale 256 B, K 384 R, U 192 R + u_scale
12 R, g 4 R. That is 0.513-0.514 of the FP16 state's checkpoint + history bytes at T1-T8 (T1: 19,104 vs 37,192 B;
T8: 27,392 vs 53,376 B); the conv state is unchanged. The separate pair's workspace is 532 B per (request, head,
token) instead of 656.

On a flush step the fold is quantized per dv row (128 keys): r = 448 / max(amax, 448 x 2^-117), code =
E4M3(value x r), round to nearest or stochastic (``stochastic_rounding="shared_value"``: the step's 32-bit
``rand_seed`` value, shared by every element, as for FP16 / BF16). ``fp8_scale_fit`` picks the row scale; both fits store the same codes:

- ``"lsq"`` (default): scale = (1/r) sum y q / sum q^2, the least-squares scale (smallest ||x - scale q||; decoded
  rows are slightly shorter than the norm fit's). It costs a few more instructions per flushed row and is compiled in.
- ``"norm"``: scale = (1/r) sqrt(sum y^2 / sum q^2). The decoded row keeps the row's L2 norm.

The FP8 Q codes do not carry the attention scale: the GDP applies it as a compile-time constant, so each distinct
``scale`` compiles its own kernels, and \|scale\| <= 1 is required. A float8_e4m3fn state takes B <= 2^20. The FP8 kernels meet the FP8 numerics gates (the
tests' FP8 standard, ``tests/fp8_reference/standard.py``) against an FP64 oracle with the same storage points. The
fused kernel and the separate pair are not byte-identical on FP8; each meets the gates.

Prefill handoff (``fp8_state.py``):

- ``gdp_conv_replay_quantize_state(state, state_out=None, state_scale_out=None, *, fp8_scale_fit="lsq", rand_seed=None,
  stochastic_rounding=None)`` turns a 16- or 32-bit state ([..., 64, 128], e.g. a prefill kernel's final state) into
  E4M3 codes and FP32 ``state_scale`` with the flush's row quantizer: the same r, codes and fit, with stochastic rounding
  from a ``rand_seed`` or round to nearest. Write the result into the new request's pool slot; nothing 16-bit has to stay
  resident.
- ``gdp_conv_replay_dequantize_state(state, state_scale, dtype=torch.float32, out=None)`` decodes codes and row scales to
  FP32 / FP16 / BF16 (one rounding of scale x code), for a prefill kernel that reads only 16- or 32-bit states (e.g.
  the next chunk of a request whose state was published by prefix caching): expand into a temporary buffer for that
  prefill, then quantize its output back.

Both run on the GPU without a host synchronization and are CUDA-graph capturable.

Numerics
~~~~~~~~

- The conv and the K / Q norms run in FP32 with one rounding per stored value (K history and Q / V buffers FP16, U FP16,
  out BF16). The solve uses FP16 tensor-core MMAs with FP32 accumulation. Against an FP64 reference that rounds at the
  same storage points, the largest errors are about 4.3e-3 of max \|out\| and 1e-3 of max \|U\|.
- **SiLU** (``silu``): ``"tanh"`` (default) computes z (0.5 + 0.5 tanh(z / 2)) with one ``tanh.approx.f32`` per channel,
  within about 1 FP16 ulp of exact SiLU for typical activations, with a larger relative error only in the far
  negative tail where \|SiLU\| is tiny, and exactly 0 for z <= -16. ``"ex2rcp"`` computes z / (1 + 2^(-z log2 e)) with
  ``ex2.approx`` and ``rcp.approx`` (about 2 FP32 ulp). It is the caller's numerics choice: the dispatch never picks or
  switches it, and every kernel computes the form passed.
- **Paths**: the fused kernel stores the same bytes as the separate path where the separate conv runs 8 channels per
  thread. At small item counts the separate conv runs 4 channels per thread and sums its K / Q norms in another order,
  which gives 1-ulp differences in some K / Q values; the fused kernel's register conv (``fused_conv_engine="registers"``)
  runs 4 channels per lane and matches the 4-channel bytes. Every other dispatch option is a speed choice with
  byte-identical outputs.
- **Gates**: beta = sigmoid(b) and log_alpha = -exp(A_log) softplus(a + dt_bias) in FP32 from the BF16 logits, with
  ``ex2.approx`` exponentials; softplus(x) = x above 20, else log1p(e) of the FP32 e = e^x by a compensated log, within 2
  ulp of the correctly rounded log1p(e) (small e are not lost when 1 + e rounds). Both kernel paths compute the same
  bits.
- **lower_bound** (optional): the lower bound L of the log decay, log_alpha = max(log_alpha, L) in FP32 right after
  every gate computation, as ``g.clamp_min(L)`` (``cake_gated_delta_product_mtp``'s ``lower_bound``; a model's decay clamp
  c is L = -c). Pass the bound here rather than clamping the ``a`` logit before the op: an equivalent bound on ``a`` must
  be rounded to BF16 per head, so every clamped gate value would differ slightly.

Draft length
~~~~~~~~~~~~

T is compiled in, and ``x`` always has T rows per request, so in_proj and the conv run on T rows. A request with
valid_len < T (a short draft) costs somewhat less than a full one. Compile the smallest T that covers the step's
drafts: padding shorter drafts to a larger T build is slower than the native build.

Launch, PDL and host cost
~~~~~~~~~~~~~~~~~~~~~~~~~

- One conv kernel and one GDP kernel (one compiled host function launches both, ``flashinfer/gdp_conv_replay_kernels/pair.py``), or
  the fused kernel, on the current torch stream of ``x``'s device. Kernels compile on first use and stay cached in the
  process. A call compiles a new variant when T, H, the dispatch row that B * H falls in (fused or separate, tuning
  knobs, gated-norm placement), the choices derived from B * H on the host (CLC or one item per CTA, pre-wait loads,
  EVICT_FIRST, z L2 prefetch, unified staging, 64-bit row offsets, the separate conv's configuration, the standalone
  norm's lanes, with a float8_e4m3fn state the FP8 path order's form and table capacity; ``KERNELS.md``, "Batch
  plan"), or another compiled-in parameter (history layout, dtypes, strides and inner sizes, options; with a
  float8_e4m3fn state also ``scale``) differs from every earlier call. B is a run-time value of the compiled code with
  every state dtype (grid, item loops, the extents of the batch tensors), so a compile happens per distinct build
  plan, not per B. Different B, H and T can therefore compile different variants: during warmup run one step at every
  batch size and shape you will call or capture, before CUDA graph capture; one batch size does not warm up the
  others in general. The calls are graph-capturable.
  Inside FlashInfer the compiled kernels of every state dtype also go to FlashInfer's CuTe DSL disk cache (module
  ``gdp_conv_replay`` in ``FLASHINFER_JIT_DIR``; ``FLASHINFER_CUTE_DSL_DISABLE_CACHE=1`` turns it off), so a later process
  loads them instead of compiling; an entry is keyed by everything its compile depends on
  (``host.py``, ``compile_kernel``). With ``FLASHINFER_DISABLE_JIT=1`` a call whose kernels are not in that cache raises FlashInfer's ``MissingJITCacheError``,
  unless ``FLASHINFER_CUTE_DSL_DISABLE_CACHE=1`` is also set, which compiles them in process. Standalone use, or an older
  FlashInfer without a compatible disk-cache API, compiles every kernel separately in each process.
- ``enable_pdl=`` **is opt-in (default False).** ``enable_pdl=True`` launches the op's first kernel as a PDL dependent of
  the caller's kernel launched just before it, under the PDL contract below. With ``enable_pdl=False`` the first kernel
  starts after its
  predecessor completes (plain stream order, no contract). The PDL chaining between the op's own kernels (separate
  conv -> GDP, and -> the standalone gated norm) is on either way.
- **PDL contract** (``enable_pdl=True``): the op may start, and read its other inputs, while its PDL predecessor (the
  kernel launched just before it on the stream, normally in_proj) still runs.

  - Complete before the op's PDL predecessor starts: all metadata (``state_indices``, ``conv_state_indices``, ``ring_start``,
    ``hist_len``, ``valid_len``, ``hist_bank``, ``rand_seed``), the pools (``state``, ``k_hist`` / ``u_hist`` / ``g_hist``,
    ``conv_state``) and the weights (``conv_weight``, ``gate_params``, the gated norm's weight).
  - The op waits (``griddepcontrol.wait``) only for the in_proj outputs: ``x``, ``ab``, and ``z`` with ``gated_norm``.
  - With PDL enabled, the predecessor produces only the in_proj outputs; metadata, pool and weight writes complete
    before that predecessor starts. A metadata-writing predecessor is outside this contract unless PDL is disabled or
    those writes are synchronized before the op. The op does not detect a violation and may read stale values.

- **PDL** (``enable_pdl=True``, recommended in serving): every op kernel waits before it reads the in_proj outputs or
  another op kernel's outputs. The separate conv triggers its dependents at entry (with either ``enable_pdl``), which lets
  the GDP load the metadata, checkpoint and history buffers while the conv runs. Launch in_proj and the op back to back
  on one stream, with nothing blocking between them (e.g. no ``torch.zeros`` of ``out``): the op's pre-wait prologue
  (metadata, history and conv-tap loads) then runs under the GEMM's tail. How much it overlaps depends on when the GEMM
  triggers its dependents: cuBLAS BF16 (nvjet) triggers early, FlashInfer's CuTe DSL ``mm_fp4`` at CTA end, and cuBLASLt
  NVFP4 (CUTLASS 3.x kernels) not at all, so the op then starts when the GEMM finishes.
- **launch_dependents=True** (with ``enable_pdl=True``): the op's last kernel (fused, GDP, or the standalone gated norm)
  triggers its dependents early (GDP / fused: from the launch's last wave; norm: after its loads), so a next kernel
  launched with PDL (out_proj or its activation quant) starts its pre-wait prologue while the op finishes. The
  dependent's wait still covers the op's full completion. On a B200 with an NVFP4 out_proj launched with PDL this saves
  0.9-1.6 us per layer, most of the layer's gain at low batch.
- **Host cost of eager calls.** The first call of a form (options, shapes, strides, dtypes, device) runs every host
  check, the dispatch and the compile-cache lookup: about 120 / 210 us on a B200 (fused / separate; with an FP8 state
  about 190 / 330 us), plus compilation on first use. Later calls of the same form reuse its launch through compiled
  TVM-FFI wrappers that check every tensor's dtype, shape, strides, alignment and device before launching; a call that
  fails those checks falls back to the full path, which raises its ValueError or validates the new form. They cost
  about 11 us (fused) / 15 us (separate pair), or 9 / 12 us when the caller passes a long-lived ``out`` and, for the
  separate pair, ``workspace=``. With an FP8 state the form includes ``scale`` (compiled in) and whether ``state_scale`` /
  ``u_scale`` are given; the scale tensors themselves are passed on every call, so new scale tensors or values reuse
  the launch: about 14 / 17 us with ``out`` and ``workspace=`` given.
  Buffers allocated per call save nothing: the op allocates from the same torch caching allocator. Replayed CUDA
  graphs have no per-call host cost. ``GDP_CONV_REPLAY_VALIDATE=1`` (read at import) sends every call through the full
  path (a debugging aid; without it no host check that guards memory or results is skipped) and adds the checks of
  device-resident values, with one host sync per call: ``state_indices`` of live rows below the pool size and
  ``conv_state_indices`` in [0, conv_state lines), ``ring_start``, ``hist_len``, ``valid_len`` and ``hist_bank`` in their
  ranges (Contract), distinct live slots in both index vectors, and ``out`` / ``workspace`` byte ranges (first to last
  byte, the gaps of strided views included) disjoint from every other argument. A failure raises ValueError before
  any launch. Do not set it while capturing CUDA graphs: the host copies are illegal during stream capture.
- **out and workspace**: ``workspace`` (uint8, 128-B aligned, at least
  ``flashinfer.gdp_conv_replay_decode.workspace_bytes(T, B, H)`` bytes, about 656 B per request, head and token; the fused
  kernel uses none) holds the separate pair's intermediates. ``workspace_bytes`` is a multiple of 256, so workspaces
  carved back to back from an aligned buffer stay aligned. The kernels write ``out`` and use the workspace asynchronously
  on the current stream until they finish: keep both alive, and do not read ``out`` or touch the workspace from another
  stream, until then. Calls in stream order may share one workspace; calls that may run concurrently (other streams, or
  graphs replayed concurrently) each need their own. A CUDA graph captures the buffer addresses: keep a captured ``out`` /
  workspace alive and unmoved for the graph's lifetime.
- **Validation**: the host checks (shapes, dtypes, strides and layouts, 16-B alignment of the pool slots, metadata,
  rand_seed, hist_bank, ab and out, x on the current CUDA device, compute capability, flush_min, history sizes) are the
  same on every path and run before the first launch. A call that fails them raises and changes nothing.

Gated RMSNorm and the next kernel
---------------------------------

``gated_norm=(z, w, eps)`` returns the GDP layer's gated RMSNorm of the GDP output instead of the raw output: per (token,
head) over the head's 64 values o, y = silu(z) o, out = RN_bf16(y / sqrt(mean(y^2) + eps) w), the gate applied before
the norm and one norm group per 64-wide head (``RMSNormGated(norm_before_gate=False)`` with group size 64; grouped norms
are not supported). z is a BF16 [B*T, 64 H] view (unit column stride, 16-B aligned base and row stride; it may be a
strided view into the in_proj output), w a contiguous BF16 [64 H], eps a float >= 0 (compiled in). The result is within
1 BF16 ulp of vLLM's Triton ``RMSNormGated`` on the raw output, with the same error against FP64 (one arithmetic in every
placement, gated_norm.py). The dispatch (``dispatch.GATED_NORM_TABLE``) runs it in the GDP / fused kernel's epilogue
(``epilogue_lanes`` or ``epilogue_smem_rows``) at small item counts and as a standalone kernel (the op's PDL dependent, in
the same host call) above; every placement gives the same bytes. ``gdp_gated_rmsnorm(x, z, w, eps)`` applies the same norm
(same kernel and bytes as the standalone placement) to rows outside the op, e.g. after prefill. It compiles per head
count, row strides, eps, ``enable_pdl`` and lane layout (4 lanes per head from rows x heads >= 98304, else 8): warm up
each combination you will capture, with a row count on each side of that bound if your row counts span it.

Prefix caching
--------------

``gdp_conv_replay_materialize`` (``flashinfer/gdp_conv_replay_kernels/materialize.py``) publishes a request's state at a history
position (its checkpoint replayed through the first m history entries, folded on tcgen05) and the matching conv window
into another pool slot, all layers in one call, with ``gdp_conv_replay``'s ``rand_seed`` / ``stochastic_rounding``. Its
per-layer pointer / stride tables come from ``gdp_conv_replay_materialize_tables``. It takes the same selection arrays as
FlashInfer's Mamba-2 ``replayssm_materialize`` and GDN ``gdn_prefix_materialize``. Call it after the step's tracker update.
Its ``hist_slots`` is the history buffers' slot count as ``hist_slots(T, layout)`` gives it (S per bank banked, R
canonical), and the tables accept the same banked [pool, H, 2, S, ...] buffers as the op. Each ``src_slots`` /
``dst_slots`` id is both the pool slot and the conv-state line, so the materializer requires co-indexed pools: a
request's ``state_indices`` and ``conv_state_indices`` must be equal (vLLM and TensorRT-LLM index both by one block / slot
id). With independently indexed pools it would publish one request's state with another's conv window; this is not
checked.

A float8_e4m3fn state is published as E4M3 codes and ``state_scale``, the format the op reads, so the published slot
costs what a live one does. Pass the scale tables from ``gdp_conv_replay_materialize_scale_tables(state_scales,
u_scales, states=states, u_hists=u_hists)`` (given the layers' state and u_hist pools, it checks each scale tensor's
shape and device against them) as the keywords ``state_scale_ptrs``, ``state_scale_slot_strides``, ``u_scale_ptrs``,
``u_scale_slot_strides``, and the op's ``fp8_scale_fit``. The fold decodes the checkpoint, K (fixed 1/448 grid), U (with ``u_scale``) and g with the
separate pair's flush arithmetic and quantizes each dv row as the flush does (stochastic rounding from ``rand_seed``, or
round to nearest). Against the separate pair's flush of the same entries the codes are identical and the scales within
a few FP32 ulps; against the fused kernel's flush, which rounds the fold operand once instead of twice, codes can
differ by one step on a small share of elements. At m = 0 it copies codes and scales.

Dispatch
--------

``dispatch.select_kernels(T, B, H, device, fused=None, hist_layout=...)`` returns a ``Plan``: the fused kernel with a knob
set, or the separate pair with conv and GDP options.

- One set of tables per architecture: compute capability 10.3 (B300) runs the B300 tables, every other device the
  B200 tables.
- Without ``gated_norm``, the head buckets are the timed head counts 3, 5, 6, 10, 12, 20, 24, 40 and 80
  (``dispatch.NORM_OFF_HEADS``); a call uses the nearest on a log scale (``dispatch.norm_off_heads``: H <= 3 -> 3, 4-5 ->
  5, 6-7 -> 6, 8-10 -> 10, 11-15 -> 12, 16-21 -> 20, 22-30 -> 24, 31-56 -> 40, 57+ -> 80); items stay B * H of the
  real H. For the tuned H 10, 20, 40 and 80, each kind of table (fused or separate, fused knob sets, separate rows) has
  a part shared by these H and per-(T, H) entries where an H's measured choice differs; a per-H entry takes precedence
  at its items. Buckets 3, 5, 6, 12 and 24 have complete tables of their own (``dispatch.NORM_OFF_TABLE``).
- Everything is keyed by B * H items, the unit of work, per T. The fused kernel runs at most item counts on both
  architectures; the separate pair wins some T / H / item ranges (on B200 mostly T3-5 above about 1000 items, on B300
  parts of T3).
- Knob sets and conv / GDP options are speed choices: outputs are byte-identical to the defaults, except where the
  conv's channels per thread change (the fused knob ``fused_conv_engine="registers"``, a register conv at 4 channels per
  thread, or a separate conv at ``channels_per_thread=4`` where the default is 8): there K / Q can differ by at most 1
  ulp. ``fused=False`` forces the separate pair (its rows cover every item count) and ``fused=True`` the fused kernel at any
  T and batch (the shared knob ranges cover every item count). Rows and knob ranges at items where the default dispatch
  does not run them serve these forced calls, untimed there. An FP32 state always runs the separate pair.
- With ``gated_norm``, ``dispatch.GATED_NORM_TABLE`` holds complete norm-on plans per T, head bucket and item count:
  the family, the norm's placement, the fused knobs and the separate options (it does not read the norm-off tables).
  Its head buckets are the timed head counts 3, 5, 6, 10, 12, 20, 24, 40 and 80 on both architectures; a call uses
  the nearest on a log scale (``dispatch.gated_norm_heads``: H <= 3, 4-5, 6-7, 8-10, 11-15, 16-21, 22-30, 31-56, 57+);
  the item count stays B * H of the real H.
- ``select_kernels`` memoizes its plans per (T, B, H, arch, fused, history layout, gated_norm); the returned plans are
  read-only.
- A range that reaches the largest tuned cell is open-ended: larger batches take its choice.

The knob sets and option names are defined in ``flashinfer/gdp_conv_replay_kernels/dispatch.py`` and in ``KERNELS.md`` (Terms).

Tuning setup and design notes
-----------------------------

**Setup.** The tables were tuned on one 148-SM B200 and one 148-SM B300 at H = 3, 5, 6, 10, 12, 20, 24, 40 and 80, per
CUDA-graph batch size, with and without the gated norm (separate tables), for the in_proj -> conv -> GDP (-> gated norm)
span in one CUDA graph with nothing else running on the GPU. in_proj was the NVFP4 GEMM of FlashInfer 0.7.0's ``mm_fp4``
(CuTe DSL backend, autotuned per shape), with the op launched after it with PDL. hist_len followed the draft-acceptance
chain of the benchmark, so the flush share matches serving. Two candidates were timed in the same process on the same
inputs, in balanced order, over several processes and input seeds; a choice was adopted when it was faster at two
standard errors on "layer" (GEMM start to op end) or "post" (GEMM end to op end) without being slower on the other.
Where CuTe DSL 4.8 and 4.9 preferred different choices, the tables take the one with the smallest worst-case slowdown
over both versions. Ties take a neighbouring range's choice, so the tables have as few ranges as the measurements allow.

**FP8 plans.** The FP8 plans are complete norm-on plans per T, head bucket and item count
(``dispatch.FP8_GATED_NORM_TABLE``, one table per architecture); a call without the gated norm runs its norm-on plan
without the norm (KERNELS.md, "Dispatch" under the FP8 state). The plans are the 16-bit plans with FP8-specific
changes, each measured on B200 against the plan without it, mostly with the gated norm; they are less completely
tuned than the 16-bit tables. On B300 the 80-head bucket runs its own table's plans; the other buckets take the B200
plan where it runs the fused kernel and their own table's separate plan elsewhere
(``dispatch.FP8_GATED_NORM_OWN_HEADS``). The measurement notes next to these rows in ``flashinfer/gdp_conv_replay_kernels/dispatch.py`` and the kernel files name two kinds
of runs: a *screen* times both candidates over 12 input sets; a *placed* run also builds each candidate with its code
shifted by 1 to 3 no-op instructions (the bench-only ``layout_pad``) and averages over the shifts, so that a change of
instruction placement is not counted as a gain. Changes below about 1 % were confirmed placed. "Faster on post and
layer" means faster at two standard errors on both metrics.

**Tuning assumption.** With nothing else on the GPU the op has every SM, and many choices depend on wave
quantization (items per wave of resident CTAs, below). Work that overlaps the op, such as kernels on another stream,
changes the best choices. The in_proj precision and backend can change the op's latency through the SM clock and PDL
overlap. The dispatch tables do not specialize on the in_proj precision or backend.

**Why the tables look irregular.** Each range holds the choice selected at its measured cells, and choices that
tie are merged. So fused and separate can alternate across T and item counts, and neighbouring ranges can differ in
one knob.

**Even waves and stragglers.** A B200 or B300 keeps 592 GDP CTAs resident (148 SMs x 4 CTAs, limited by shared
memory). Up to 592 items, each item has its own CTA. Above that the kernels claim items with CLC, so a CTA that
finishes early takes the next item. Flush items cost about 1.5x a non-flush item, so without claiming, a batch with
a few flush items in its last wave would wait on those stragglers. Some options are wave-dependent for the same
reason: EVICT_FIRST acts only at 2-18 waves (the FP8 separate GDP also above 18), and history loads before the PDL wait
only up to 2 waves.

**Throughput and latency.** Below one wave (B * H <= 592) a step is latency-bound: each item's conv -> recurrence chain
is the critical path, so fusing the two kernels and issuing the first item's loads early win, and the fused kernel runs
there at almost every T, head bucket and item count. The exceptions run the separate pair: B300's FP8 plans for the
80-head bucket at every item count at T5 and from 561 items at T1 and T4, and a few 16-bit T3 ranges that start at 581
items and straddle one wave (the 20-head bucket norm on, and on B300 norm off and the 24-head bucket norm on). At many
waves the kernels are throughput-bound (DRAM bytes and SM instruction issue at 4 CTAs per SM). There, fewer
instructions, L2 policies and the separate pair's leaner per-kernel code can beat the fused kernel, which is why B200
alternates between the two by T and batch.

**B200 and B300 clocks.** The fused kernel is issue-bound and its time scales with the SM clock. During layer timing
the B200 runs well below its 1.83 GHz maximum (1.2-1.4 GHz under the in_proj GEMM's power draw), while the B300 holds
about 2.0 GHz. That favours the fused kernel on B300, where it runs at almost every T and batch, while B200 keeps the
separate pair in several windows. A candidate that draws less power and so runs at a higher clock counts as faster.

**Other choices.**

- The checkpoint is FP16 by default. BF16 trades precision (8 vs 11 significant bits) for range, and FP32 is the
  accuracy-first option at about 2x the cost.
- The ``"tanh"`` SiLU saves one special-function operation per channel over the ``"ex2rcp"`` form at no visible accuracy cost.
- History sizes and conv-state rows default to the minimum the contract needs (``hist_slots``, ``conv_state_rows``);
  larger allocations work up to ``hist_slots(8, hist_layout)`` (banked S 16, canonical R 24) and ``conv_state_rows(8)``
  (12 rows), the sizes T = 8 needs.

Benchmark
---------

``benchmarks/bench_gdp_conv_replay.py`` times CUDA-graph replays of the op with CUPTI (per sample, first kernel start to
last kernel end). Per (T, B) it reports **op** (the op alone), **layer** (an in_proj-shaped NVFP4 GEMM writing x / ab,
``flashinfer.mm_fp4`` with the weight and activations quantized outside timing, then the op; ``--inproj bf16`` for a BF16
GEMM; ``--hidden`` sets the GEMM's input width, default 10240 as an example) and the GEMM alone; op and layer are the mean
over hist_len draws of the per-draw median. op is timed first, in its own block after as many warm-up samples as it
times, so it runs at its own sustained SM clock rather than one lowered by the GEMM's power draw. Before every sample,
outside the timed span, it prepares the step the way the dispatch tables were tuned: it restores the tensors a step
evolves and copies in the sample's hist_len draw, resets persisting L2 lines and flushes L2 by reading a buffer twice
its size, and sleeps 4 times the graph's wall time (a cooldown). ``--timer flashinfer`` uses
``flashinfer.testing.bench_gpu_time`` (cold L2, no restore or cooldown) instead. hist_len follows the stationary law of
a draft-acceptance chain with the one-parameter conditional-acceptance law P(c = k) = p^(k - 1) (1 - p) for k < T and
p^(T - 1) at k = T, p = 0.778 by default (``--draft-length D --mean-acceptance A`` fits p to a mean accepted length
instead). ``--fused on / off`` forces a path, ``--json`` writes every record. By default, both layer and op timings include
the gated RMSNorm (in whichever placement the dispatch picks; ``--gated-norm-placement`` forces one); ``--no-gated-norm``
times the op without it, and ``--gated-norm-compare`` adds the op followed by a separately launched norm (``layer_sep`` /
``op_sep``). ``--state-dtype fp8`` times the float8_e4m3fn state (the same inputs quantized to E4M3 with ``host``'s
quantizers, the op's default ``fp8_scale_fit`` and stochastic rounding); the default is the FP16 state.

``--baseline cake`` also times, right after the op and the same way, a baseline of two FlashInfer ops:
``flashinfer.mamba.causal_conv1d_update`` (a speculative multi-token update with its own BF16 conv state; at T > 1 one
launch each for V, K and Q, so the next op reads k and v without a copy) followed by ``cake_gated_delta_product_mtp`` on
views of the conv output and ab (FP16 state, the op's rand_seed, in-kernel q / k L2 norm, final state written back to
its slot), and reports speedup = baseline / op. The baseline does not include the gated RMSNorm, the history appends,
the replay of the accepted entries or the checkpoint flush: compare it with ``--no-gated-norm``. ``--baseline
cake-snapshots`` also writes the state after every token (``ssm_state_indices``), the form a speculative step needs to
resume from any accepted length. On a B200 at the table's shapes the op (without the norm) is 2.6-4.1x faster than the
baseline at T > 1 and 1.3-2.3x at T 1. ``--baseline cake-verify`` is the like-for-like baseline of a verify step with
the norm: the snapshot form at T > 1 (a verify step must be able to roll back), the in-place form at T 1, then the
gated RMSNorm on cake's output (this package's standalone norm kernel, standing in for a framework's norm kernel);
compare it with the op as dispatched, with the norm.

.. code-block:: bash

   python benchmarks/bench_gdp_conv_replay.py --T 8 4 2 1 --batches 1 16 64 256 --heads 80
   python benchmarks/bench_gdp_conv_replay.py --T 8 4 2 1 --batches 1 16 64 256 --heads 80 --state-dtype fp8

The dispatch tables were tuned with a paired in-process harness that prepares every replay the same way, samples the
SM clock and compares candidates in the same process in balanced order. This benchmark reports absolute times of one
configuration: use it to reproduce a cell or to compare two builds on the same GPU.

.. currentmodule:: flashinfer.gdp_conv_replay_decode

API
---

.. autosummary::
    :toctree: ../generated

    gdp_conv_replay
    gdp_gated_rmsnorm
    hist_slots
    conv_state_rows
    ring_start_modulus
    workspace_bytes
    gdp_conv_replay_materialize
    gdp_conv_replay_materialize_tables
    gdp_conv_replay_materialize_scale_tables
    gdp_conv_replay_quantize_state
    gdp_conv_replay_dequantize_state
