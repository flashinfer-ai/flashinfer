# Qwen 3.5 gated attention block (experimental)

**Status: experimental API and experimental backend.** Everything here -- the names, the signatures, the three forms and
the cuDNN Frontend kernels -- may change or be removed without deprecation. Calling an entry point of
`flashinfer.qwen_3_5_block` is the opt-in (it emits the standard `ExperimentalWarning` once); no environment variable is
read, nothing is reachable from a stable API's `backend="auto"`, and nothing is registered for ahead-of-time compilation
(JIT only, never in `flashinfer-jit-cache` / `flashinfer-cubin`).

## What it computes

The whole full-attention sub-layer of a Qwen3.5-style model, from the post-layernorm hidden states to the attention
output, in bf16 on SM107 (Rubin, compute capability 10.7):

```
hidden_states [T, d_model]
  -> (1) QKV + gate projection            W_qkvg [n_qkvg, d_model], bands Q | GATE | K | V
  -> (2)+(3) QK-RMSNorm + partial RoPE     fused into (1)'s epilogue (zero-centred norm weights as (1 + w); rope_dim leading dims rotate)
  -> (4w) paged-KV write-through           post-RoPE K / V rows into the serving stack's cache at slot_mapping (folded into (1), or into
                                           (2)+(3)'s launch on the lowered decode chain below 128 rows)
  -> (4) GQA attention, head dim 256       over the step's own tokens (prefill) or the cache (extend / decode), causal, bottom-right diagonal
  -> (5) O *= sigmoid(GATE)                in (4)'s epilogue (prefill / extend) or in the decode split's combine
  -> (6) out projection                    W_o [d_model, H_q * 256]
  -> out [T, d_model]
```

Three serving forms over the stack's own paged KV cache, each its own compiled plan:

| form | entry point | step | what attention reads |
|---|---|---|---|
| prefill | `qwen_3_5_block_bf16_prefill` | a uniform `[batch, seq]` step, no cached prefix | the step's own tokens |
| extend | `qwen_3_5_block_bf16_extend` | a packed step of new tokens behind cached prefixes (chunked prefill, prefix-cache hit, speculative verify; an empty prefix is the prefill case), bounded by a token capacity | each sequence's whole logical range from the cache |
| decode | `qwen_3_5_block_bf16_decode` | a uniform `[batch, q_len]` step, `q_len = 1 + drafts` | the cache (the Rubin d256 decode tile -- 16 / 32 / 64 columns in one token unit, two units past them -- split-KV with the gate in the split combine; the paged prefill tile with the group packed where a wider step fills the part; `decode_split_kv=1` runs the decode tile unsplit with the gate as its own launch) |

`prepare_qwen_3_5_block_bf16(form, ...)` returns the plan behind each form (`Qwen35BlockPlan`: `run`, `workspace_size`,
`declaration`, `supports`); `Qwen35BlockWrapper(workspace_buffer, kv_layout, geometry=...)` is the same thing in
FlashInfer's `plan()` / `run()` idiom over a caller-owned workspace -- the serving idiom. The functional entry points are the
convenience form: they keep a small LRU (32 entries, one per shape bucket, each owning a zeroed workspace) keyed on exactly what
a plan compiles in, so a serving stack's shape buckets need no bookkeeping of their own; a plan a CUDA graph was captured over
outlives its eviction (rules 6 and 7 of "Capture and replay"), and `flashinfer.experimental.qwen_3_5_block.api.clear_plan_cache()`
is the one call that drops them all.

**The decode step on cc 10.7 runs the cuDNN Frontend defaults** (none of them passed by this block): at decode row
counts (`batch x q_len <= 128`) stage (1) is lowered to the small-M slab GEMM and a norm + RoPE pass, and below 128 rows (or at `q_len`
1) that pass also writes the pools -- no separate cache-write launch, six launches per step with the split combine instead of seven --
and the chain's norm + RoPE pass, decode tile and split combine launch as programmatic dependent launches (the FROST GEMM stages do
regardless). Both are performance-only (`out` and the pools are bitwise the plain chain; tested) and both read back in
`plan.declaration`: `cache_write_in_norm_rope`, `use_pdl` (the resolved switch), `use_pdl_requested` (`None` = the default),
`use_pdl_effective` and `pdl_stages`; `"_CacheWrite"` is absent from `stages` where the write-through is folded in.

## Members served

One block, members by geometry: the kernels serve every GQA geometry at head dim 256 that passes the geometry gate
(`Qwen35BlockGeometry.unsupported_reason`: `d_model % 256 == 0`, `rope_dim` 64 or 128), and the tests pin the family's rows -- the
Qwen3.5-397B shards (32 / 2 at `d_model` 4096; 24 / 2 at 2560 for the 27B-class shards) and the **Qwen3.8-27B dense attention layer**
(`d_model` 5120, 24 query / 4 KV heads x 256, `rope_dim` 64, `qk_norm_eps` 1e-6; `n_qkvg` 14336, GQA group 6), the geometry row cuDNN
Frontend `4c8e24355` pins in its own layout contract and family table. For that member the three forms are validated here at the shapes
a serving stack hands over: decode `q_len` 1 at page 16 and 4 at page 32 (batch 1 and 4, a padded entry among them, contexts to 2048
keys) on the packed decode tile's claimed routes, extend as a 512-token step with an empty prefix and as a 512-token chunk behind a
512-row cached prefix, the dense prefill at 512 tokens, and the packed K|V pool of "Arguments and layouts" -- the row
`qwen_3_5_block_support(...)` advertises, with every declination around it (another `rope_dim`, another head dim, a `d_model` off the
projection tile, a step past 32 decode rows) typed by name. No performance number is claimed for it in this draft.

## A step, vLLM-shaped

```python
import torch
from flashinfer.qwen_3_5_block import (
    Qwen35BlockGeometry, qwen_3_5_block_support, qwen_3_5_block_pack_weights,
    qwen_3_5_block_rope_tables, qwen_3_5_block_bf16_decode, qwen_3_5_block_bf16_extend,
)

geometry = Qwen35BlockGeometry(d_model=4096, num_qo_heads=32, num_kv_heads=2)   # Qwen3.5-397B at TP 1; 16 / 1 at TP 2, 8 / 1 at TP 4, ...
# the Qwen3.8-27B dense attention layer: Qwen35BlockGeometry(d_model=5120, num_qo_heads=24, num_kv_heads=4) -- see "Members served"
assert qwen_3_5_block_support(torch.device("cuda"), geometry).served               # the init-time dispatch predicate (never raises)

# load time: the merged qkv_proj weight (rows [q_proj (per-head [q_h | gate_h]) | k_proj | v_proj]) -> the block's bands
weights = qwen_3_5_block_pack_weights(layer.qkv_proj.weight, layer.q_norm.weight, layer.k_norm.weight, geometry)
w_o = layer.o_proj.weight                                                           # [d_model, H_q * 256], used as is

# per step: the cache the stack allocated (FlashInfer NHD 5-D [num_pages, 2, page_size, H_kv, 256]; HND, a (k, v) pair, or the stack's
# packed K|V pool [num_pages, H_kv, page_size, 512] as kv_layout="UNIFIED" also bind)
cos, sin = qwen_3_5_block_rope_tables(positions, rotary_emb.cos_sin_cache)        # or the tables the stack already holds
out = qwen_3_5_block_bf16_decode(hidden_states, cos, sin, weights, w_o, geometry=geometry,
                                 kv_cache=kv_cache, slot_mapping=slot_mapping,
                                 block_table=block_table[:num_reqs], seq_lens=seq_lens[:num_reqs], q_len_per_req=1)

out = qwen_3_5_block_bf16_extend(hidden_states, cos, sin, weights, w_o, geometry=geometry,
                                 query_start_loc=query_start_loc, kv_cache=kv_cache, slot_mapping=slot_mapping,
                                 block_table=block_table, seq_lens=seq_lens,
                                 token_capacity=max_num_batched_tokens, num_actual_tokens=num_tokens)
```

## Arguments and layouts

- **`kv_cache`**: FlashInfer's 5-D `[num_pages, 2, page_size, H_kv, D]` (`kv_layout="NHD"`) or `[num_pages, 2, H_kv, page_size, D]`
  (`"HND"`) buffer, a `(k_cache, v_cache)` pair of 4-D tensors in those layouts, or -- `kv_layout="UNIFIED"` -- the serving stack's
  packed K|V pool: ONE `[num_pages, H_kv, page_size, 2 x D]` tensor per layer with K in columns `[0, D)` and V in `[D, 2D)` of every
  row (the 24 / 4 model family's `[pages, 4, 16 or 32, 512]` bf16 cache), bound as its two half views `kv[..., :D]` / `kv[..., D:]`
  (both with strides `(H_kv x page_size x 2D, page_size x 2D, 2D, 1)` on a contiguous pool; cuDNN Frontend's `unified` pool
  layout); bf16. The block binds its `[num_pages, H_kv, page_size, D]` views by strides (no copy, no repack); `D` must be
  contiguous, every other stride a 16-byte multiple, the base 16-byte aligned. `page_size` is a positive multiple of 16
  (16 / 32 / 64 / 128 validated) and is read from the cache's shape by the functional entry points. The pools' page count, layout
  and strides are compiled into a plan: another cache is another plan. The Qwen 3.8 sibling package spells its own stack's
  NHD-ordered row `[num_pages, page_size, H_kv, 2 x D]` with the same word: the same binding, each stack's own axis order.
- **`block_table`**: the dense `[batch, max_pages]` int32 table as vLLM holds it (row `0` = the NULL block of a padded
  entry); any row stride (a row slice of a wider table binds as a view) -- the row stride is compiled in, so plan with the
  table the steps will bind. The CSR triple (`kv_indptr`, `kv_indices`, `kv_last_page_len`) is not accepted.
- **`seq_lens`**: `[batch]` int32, the LOGICAL KV length INCLUDING the step's new tokens (`0` = a padded entry).
- **`query_start_loc`** (extend): `[batch + 1]` int32 prefix sums of the new tokens per sequence (zero-length pads).
- **`slot_mapping`**: `[rows]` int32 / int64 flat slots `page * page_size + offset`; a negative slot writes nothing.
- **`rope_cos` / `rope_sin`**: `[rows, rope_dim]` tables with duplicated halves (what HF `apply_rotary_pos_emb` holds);
  `qwen_3_5_block_rope_tables(positions, cos_sin_cache, out_cos=, out_sin=)` builds them from vLLM's rotary cache. mRoPE / YaRN /
  NTK differ only in how the table is built.
- **`hidden_states` / `out`**: contiguous `[rows, d_model]` bf16 (prefill also takes `[batch, seq, d_model]`); `out` is
  caller-owned for captured runs (allocated when `None`).
- **`num_actual_tokens`** (extend): the live token count, a host int; on a plan of at most 128 tokens it must be a multiple of
  `plan.live_rows_multiple` (32 on a 64- or 128-token bf16 plan; see "Requirements and limits"), else a typed `ValueError` names
  the remedy.
- **`decode_split_kv`** (decode): `None` = the decode split model, `>= 2` the split tile with the sigmoid gate in its combine, `1`
  the unsplit tile with the gate as its own launch (`plan.declaration["stages"]` lists `_SigmoidGate`); a performance knob --
  the same function under every value.
- Every VALUE in the index tensors is device data (never read on the host); only the FORM is checked, host-side and
  typed, before any launch.

The three cache spellings (`qwen_3_5_block_support(...).kv_layouts` / `.kv_layout_shapes`):

| `kv_layout` | the cache tensor | the block's two views |
|---|---|---|
| `"NHD"` | `[num_pages, 2, page_size, H_kv, D]`, or a `(k, v)` pair of `[num_pages, page_size, H_kv, D]` | `kv[:, 0]` / `kv[:, 1]`, the page and head axes swapped by strides |
| `"HND"` | `[num_pages, 2, H_kv, page_size, D]`, or a `(k, v)` pair of `[num_pages, H_kv, page_size, D]` | `kv[:, 0]` / `kv[:, 1]` |
| `"UNIFIED"` | `[num_pages, H_kv, page_size, 2 x D]`, the packed K\|V pool | `kv[..., :D]` / `kv[..., D:]` |

## Capture and replay

1. `prepare_*` / `plan` run outside CUDA-graph capture (they JIT-compile the kernels and allocate the workspace); under
   capture they raise a typed `RuntimeError`.
2. The FIRST `run` after a plan may be captured with no eager warm-up: the route creates nothing lazily, the captured
   execute launches only kernels and replays bitwise an eager run (tested).
3. A captured graph replays over NEW values of `seq_lens`, `block_table`, `slot_mapping`, `query_start_loc`, `hidden_states`
   and the tables written in place into the SAME buffers (addresses are baked). `num_actual_tokens` is a host int baked per
   capture: one capture per live-count bucket, shorter steps padded (finite pad rows, slot `-1`, `seq_lens == 0` for padded
   sequences) -- vLLM's capture-size buckets.
4. The pools must be FINITE where the kernels read past `seq_lens` inside the last live page (a zero-initialised cache is).
5. One plan / wrapper is a single-writer resource: do not re-plan while a captured or in-flight `run` may read its buffers.
6. The functional entry points under capture run the bucket's CACHED plan: a bucket already in the LRU is a hit and its run is
   captured; a cold bucket raises a typed `RuntimeError` (warm it with one eager call of the same entry point outside the
   capture -- a serving stack's warm-up step -- or run an explicit plan). The plan a graph was captured over is RETAINED when
   the LRU evicts it (the graph baked that plan's workspace and buffers), so any number of buckets may be captured through the
   functional entry points and replayed in any order; the bucket asked for again revives the retained plan (no second compile,
   no second workspace). Tested: bucket A captured, 33 more buckets, freed storage reused, A replayed bitwise.
7. `clear_plan_cache()` is the ONLY release of those plans and their workspaces: call it when no graph captured over a
   functional-entry plan can replay any more (after `graph.reset()`, at model teardown), never while one may; under capture
   it is refused (typed `RuntimeError`).

## Errors

| condition | exception |
|---|---|
| not cc 10.7; `nvidia-cutlass-dsl` absent, below 4.8.0 or without the Rubin target; f16 / fp8 on the bf16 entry; `head_dim != 256`, `d_model % 256`, `rope_dim` not 64 / 128, more than 32 decode rows | `NotImplementedError` naming the device / version / feature (and `qwen_3_5_block_support` reports it without raising) |
| a malformed tensor (dtype, rank, shape, strides, alignment, device), a page size off the contract, a call outside the plan's capacities, a token count off the small-capacity plans' multiple | `ValueError` naming the operand and the expected form |
| a `UNIFIED` cache that is not ONE 4-D `[num_pages, H_kv, page_size, 2 x D]` tensor (a 5-D buffer or a `(k, v)` pair under that spelling, another trailing shape, another dtype, a head dim that is not contiguous, a stride or a base off the 16-byte rule), or a cache of another layout / page count than the plan's pools | `ValueError` naming the operand and the expected form -- for a 5-D buffer or a pair, the spelling it binds under |
| `prepare` / `plan` under capture; a functional entry point under capture on a bucket without a cached plan; `clear_plan_cache()` under capture | `RuntimeError` naming the remedy |

No silent fallback: an unserved case never runs a slower path.

The probe and the plans share ONE geometry gate (`Qwen35BlockGeometry.unsupported_reason`: `head_dim`, `d_model`, `rope_dim`),
so a geometry `qwen_3_5_block_support` advertises is one every form's declaration admits in every row bucket, and a geometry it
declines is the same typed `NotImplementedError` from `prepare_*` / `plan` before any cuDNN Frontend code runs. The gate's constants are
cuDNN Frontend's (the fused projection's epilogue subtile, the norm + RoPE kernels' lane shuffle, the decode row cap, the
page sizes); the first probe on a served device and the first plan re-read them from the installed package and refuse a drift loudly, and
`tests/experimental/qwen_3_5_block/test_admission.py` pins the gate against the package's own stage checks.

## Requirements and limits

- SM107 (Rubin, cc 10.7) only; `nvidia-cutlass-dsl >= 4.8.0` (the first wheel with the `sm_107a` target; also the package minimum;
  the kernels still gate at runtime and decline by version); `nvidia-cudnn-frontend >= 1.36.0` (the first release
  whose SM107 d256 decode kernel drains its K/V ring before the load warp exits; FlashInfer's package-wide floor is unchanged -- the
  block declines by version, `support.CUDNN_FRONTEND_REQUIRED`); torch with CUDA 13; `cuda-python`.
- bf16 activations, weights and pools; `head_dim = 256`; `d_model % 256 == 0`; `rope_dim` 64 (the Qwen3.5 value) or 128
  (`qwen_3_5_block_support(...).rope_dims`: the fused norm + RoPE projection rotates whole 64-column epilogue-subtile pairs below
  the head dim, and the norm + RoPE kernels of the lowered decode chain shuffle 16 x a power-of-two elements -- 32 / 256 fail the
  first rule, 192 the second); GQA groups as the Qwen3.5 shards and the Qwen3.8-27B dense layer have them
  (32 / 2, 24 / 2, 24 / 4, 16 / 1, 8 / 1, 4 / 1 ...); the decode envelope `q_len_per_req <= 4` claimed (the packed 16- / 32-column decode
  tile), up to 32 routed and declared -- the 64-column tile in one or two token units, the paged prefill tile with the group packed
  where the step fills the part (`batch x num_kv_heads >= 64`), the unpacked tile past a group's packed routes;
  `plan.declaration["decode_route"]` names the kernel, its width, token units and KV streams -- and a typed decline past it; no LSE
  output, no sliding window, no soft-cap, no fp8
  KV cache in this draft (the dtype suffix plan: `_fp8` / `_mxfp8` entry points later; the KV-cache dtype becomes an argument).
- EXTEND plans of at most 128 tokens (`token_capacity <= 128`) run the out projection on the small-capacity GEMM tile, whose
  token rows are the kernel's epilogue-vector axis: every `num_actual_tokens` must be a multiple of `plan.live_rows_multiple`
  (the widest vector that divides the capacity -- 32 on a 64- or 128-token plan, 16 on a 48-token plan, in bf16;
  `plan.declaration["out_proj_tile"]` names the tile). `run` refuses a live count off the multiple, typed, before any launch;
  hand `num_actual_tokens=None` with the token tensors at the capacity (pad rows finite, slot `-1`), round the live count up
  with pad rows, or plan above 128 tokens, where the forced 256-wide tile takes any count. vLLM's buckets (`max_num_batched_tokens`, thousands) are above the route; small verify batches
  on a small-capacity plan are what the rule guards. The cuDNN Frontend-side fix (declaring the live rows without the vector
  divisibility on that route) lifts the rule in a later cuDNN Frontend release.
- The first plan of a form pays the JIT (tens of seconds); later plans of the same kernels are served from the in-process memo
  and, across processes, from the compiled-plan cache below.

## Caches and environment

The kernels run from the installed `cudnn` package, whose two on-disk caches are process-wide: every FlashInfer path that runs cuDNN
Frontend kernels shares them. At the first plan the adapter puts both under FlashInfer's cache root (`FLASHINFER_CACHE_DIR` =
`$FLASHINFER_WORKSPACE_BASE/.cache/flashinfer`, `~/.cache/flashinfer` by default), the compiled-plan cache through FlashInfer's one
setting for it, unless the caller already chose a location; `plan.declaration["caches"]` reports the locations in use.

| cache | default location | variables honoured |
|---|---|---|
| compiled plans (the exported kernel objects of `compile_cached`, reloaded in milliseconds at the next start-up instead of a full JIT) | `FLASHINFER_CACHE_DIR/cudnn_frontend/compiled_plans` | `CUDNN_FRONTEND_COMPILED_CACHE=<dir>` or `cudnn.frost.compiled_cache.set_cache_dir()` (a location of your own; it wins over the default), `CUDNN_FRONTEND_DISABLE_COMPILED_CACHE=1` (no persistence: every process JITs), `CUDNN_FRONTEND_COMPILED_CACHE_MAX_BYTES` (the prune cap, 4 GiB; `0` = never prune), `CUDNN_FRONTEND_COMPILED_CACHE_INPROCESS_MEMO=0` (every compile reaches the files; a test knob) |
| rendered GEMM sources (the generated kernel modules the JIT imports; content-addressed, small) | `FLASHINFER_CACHE_DIR/cudnn_frontend/gemm_sources` | `CUDNN_FRONTEND_GEMM_KERNEL_CACHE=<dir>` (set it yourself to choose; the adapter sets it only when unset, since cuDNN Frontend reads this variable live) |

The CuTe DSL's own MLIR cache (`CUTE_DSL_CACHE_DIR`) is the DSL's business, as for every CuTe DSL kernel in FlashInfer. Other
variables cuDNN Frontend reads, all tuning or debugging knobs with sound defaults, none required: `CUDNN_FRONTEND_GEMM_ARCH_FAMILY`
(pins the GEMM template family, `sm100` on SM107), `CUDNN_FROST_DISABLE_MIXED_CGA` (disables the mixed-cluster fallback of the GEMM
JIT), `FROST_THD_CLUSTERS` / `FROST_THD_CTAS` / `FROST_THD_CTAS_PER_SM` (debug overrides of the packed-attention grid),
`XDG_CACHE_HOME` (only where a cache was not redirected). The adapter never sets `CUDNN_FRONTEND_ENABLE_FROST_ENGINES`: the block's
projections take cuDNN Frontend's capture-safe JIT route without it. cuDNN Frontend's own experimental banner
(`<class> is an experimental API`) is filtered: FlashInfer's `ExperimentalWarning` is this API's single opt-in signal.

## Where the kernels come from

The kernels are cuDNN Frontend's: the installed `nvidia-cudnn-frontend` package (imported as `cudnn`, `>= 1.36.0`) provides the
block's forward (`cudnn.gated_attention_block.GatedAttentionBlockFwd`) and everything under it -- the projection GEMMs, the norm + RoPE
kernels, the cache write, the FROST SDPA tiles and the native SDPA launch binder. `qwen_3_5_block_support(...).source` reports the
installed version. The process imports `cudnn` (and with it the cuDNN library) at the first plan, never at FlashInfer import time.

## Validation

`tests/experimental/qwen_3_5_block/`: the three forms against an fp32 torch oracle over the full sequences (Qwen3.5 24 / 2 at
`d_model` 2560 and 32 / 2 at 4096, page 16 / 32 / 64 / 128, both cache layouts and the `(k, v)` pair spelling, short / long /
padded sequences, decode `q_len` 1 and 4 on the packed tile, 3 / 4 on the 64-column tile in one token unit, 8 on two token units
and 32 on the unpacked tile, the paged prefill route of a part-filling batch (32 / 2 at batch 32, `q_len` 8), the lowered small-M
decode chain against its fused-fork control arm, the split model, an explicit
split and the unsplit tile with the gate as its own launch, the separate cache-write launch and the default decode chain --
programmatic dependent launch on, the write-through folded into the norm + RoPE launch -- bitwise the plain chain, extend behind
prefixes and as two
chunks, the bounded token count and the small-capacity plans' live-row rule), CUDA-graph capture of the FIRST run of every form
under `set_sync_debug_mode("error")` replayed bitwise (decode also over a new step), the functional decode captured through the
plan cache and replayed bitwise after 33 more buckets evicted its plan and storage of the workspace's size was reallocated (the
plan and workspace retained, `clear_plan_cache()` their release), cached steps under the same mode, the typed
declines at plan time and at run time, the compiled-plan cache's location and reload path, the weight packer at TP 1 / 2 / 4 / 8
(bitwise the cuDNN Frontend loader), the RoPE table helper, the plan cache's ownership contract on CPU (an eager-only plan freed
at eviction, a captured one retained and revived, a cold bucket under capture refused) and the import-isolation test (no
`cudnn` import before the first plan). The Qwen3.8-27B dense member (24 / 4 at `d_model` 5120, `test_dense_27b.py`): decode `q_len` 1 at page 16
and 4 at page 32 at batch 1 and 4 (a padded entry among them, contexts to 2048 keys) on the packed decode tile's claimed routes, a
512-token extend step with an empty prefix and a 512-token chunk behind a 512-row cached prefix, the dense prefill at 512 tokens, the
probe's verdict and the typed declines around the geometry; the packed K|V pool (`kv_layout="UNIFIED"`) bitwise the two-tensor HND
pool holding the same bytes on the decode and the extend forms, its half views' identity and strides, and every malformed packed
pool refused by name.
Validated on an SM107 (cc 10.7) GPU with `nvidia-cutlass-dsl` 4.8.0, torch 2.14 and cuDNN Frontend 1.36; the public and internal CI matrices have no SM107 runner, so the GPU tests skip there and the CPU tests
(support, weights, RoPE, plan cache, isolation) run everywhere. The CI image policy now pins `nvidia-cutlass-dsl` 4.8.0;
the runtime gate still declines unsupported targets. The CPU tests that read cuDNN Frontend's declarations skip by name below
`nvidia-cudnn-frontend` 1.36.0.

No performance number is claimed in this draft. The Rubin decode levers (the 64-column decode tile, the decode-grid split combine
and its lean group walk, the lowered small-M decode chain) and the decode step's measured defaults (programmatic dependent launch
on the decode tile's routes, the paged write-through folded into the norm + RoPE launch: six launches per step instead of seven on
cc 10.7) ship in the cuDNN Frontend release the block requires.

Owner: @RomanAnders90. Tracking issue: #6805. Graduation intent: follow each cuDNN Frontend
release while the decode levers land, finalise the signatures with the vLLM integration, then graduate to a stable
attention namespace with `docs/api/` pages.
