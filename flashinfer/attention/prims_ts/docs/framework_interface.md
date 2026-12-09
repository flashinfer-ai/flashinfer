# PrimTS Framework Interface and Call Structure

This document defines the target PrimTS attention interface and call lifecycle
for serving frameworks (such as vLLM and SGLang). Every PrimTS family follows
this structure so an engine integrates one uniform pattern across prefill,
decode, sparse attention, and CUDA graphs without per-layer wrapper caches,
manual workspace slicing, or permanent capture-time wrapper pinning.

For low-level execution rules (`validate=False`, PDL, global scale types,
compile cache), see the [runtime contract](runtime_contract.md).

## Design principles

1. **One persistent shared workspace per compatible layout family / KV-cache group.**
   Query an upper-bound byte size once at startup from pure scalars—using
   `get_*_max_workspace_size` when split-KV scratch is non-monotonic in batch
   or route count, or `get_*_workspace_size` at maximum capacities when scratch
   is monotonic. Allocate one contiguous `torch.uint8` CUDA tensor, zero it
   once, and pass the **full unsliced tensor** to every compatible plan on that
   stream.
   - **Layout compatibility:** Paged Decode and QToken-KV-block-sparse share
     the same tail-anchored zero-at-rest control layout and can freely share
     one zero-initialized arena. Context, Block-Sparse, and MLA plans do not
     reserve that tail suffix, so keep them on their own shared arena (or
     re-zero the Decode/QToken tail before resuming Decode/QToken plans).
2. **Plan once per step in the attention metadata builder (scalar-only, outside capture).**
   `plan()` takes only geometry, capacities, dtypes, and `workspace_buffer`. It
   never requires dummy Q/K/V/table tensors and never binds per-layer K/V cache
   pointers.
3. **Run across every layer with that layer's K/V and uniform `validate=False`.**
   One planned wrapper serves every transformer layer that shares the step's
   query layout and metadata. Each layer passes its own K/V cache (and optional
   scale factors) to `run()`. Wrappers that lazily prepare on the first `run()`
   (such as `QTokenKvBlockSparsePagedTSWrapper`) always validate on that first
   preparation even when `validate=False`, so layer loops stay uniform without
   special-casing layer 0.
   - Unchecked runs (`validate=False`) reuse the prepared `qo_indptr` storage
     and require every layer's K/V (and scales) to preserve the prepared dtype,
     layout, and contiguity contract.
4. **Stateless wrappers after CUDA Graph capture (when caller owns all live inputs & scratch).**
   Mutable per-run scratch lives in the caller-owned `workspace_buffer`.
   Zero-at-rest control state sits at fixed per-device offsets anchored to the
   buffer end. Read-only ABI placeholders and uniform route offset tables live
   in process-lifetime immutable caches (`common/workspace.py`) that synchronize
   once on cold creation before publication. When the caller supplies
   `workspace_buffer`, explicit `out`, caller-owned `qo_indptr` (packed Q), and
   any device-tensor global scales, a captured graph references no
   wrapper-owned GPU allocations, so the wrapper can be dropped after capture
   (caller-owned tensors must still outlive every captured graph).

## Lifecycle and call structure

```mermaid
sequenceDiagram
  participant E as Engine startup
  participant M as Metadata builder (outside capture)
  participant L as Layer loop (eager or inside capture)
  participant G as GPU (one stream)

  E->>E: ws_bytes = get_*_max_workspace_size(max_tokens, max_reqs, ...)
  E->>G: workspace = torch.zeros(ws_bytes, dtype=uint8)
  Note over E,G: Warm up each capturable configuration eagerly once

  rect rgb(240, 248, 255)
    Note over M,G: Per step (or per capture bucket)
    M->>M: wrapper.plan(routes, ..., workspace_buffer=workspace)
    loop layer_idx = 0 .. num_layers - 1
      L->>G: wrapper.run(q[l], kv[l], ..., qo_indptr=qo_indptr, out=out[l], validate=False)
    end
  end
  Note over M: After graph capture, wrapper can be dropped (keep workspace, out, qo_indptr, scale tensors)
```

### Startup: allocate one shared workspace from scalars

```python
import torch
from flashinfer.attention.prims_ts import (
    QTokenKvBlockSparsePagedTSWrapper,
    get_q_token_kv_block_sparse_max_workspace_size,
)

# 1. Size once at engine startup from scalars (covers both prefill and decode,
#    including non-monotonic split-KV peaks and legal group sizes).
ws_bytes = get_q_token_kv_block_sparse_max_workspace_size(
    max_num_tokens,
    max_num_requests,
    num_qo_heads,
    num_kv_heads,
    head_dim,
    page_size,
    block_topk=block_topk,
    max_seq_len_kv=max_seq_len_kv,
    device=device,
    q_dtype=q_dtype,
    kv_dtype=kv_dtype,
    out_dtype=out_dtype,
    kv_block_size=kv_block_size,
    packed_query=True,
    split_kv=None,  # bounds both split_kv=False (prefill) and split_kv=True (decode)
)
shared_workspace = torch.zeros(ws_bytes, dtype=torch.uint8, device=device)
```

### Per step: plan once outside capture, run every layer

```python
# 2. Plan once in the attention metadata builder (outside CUDA Graph capture)
#    using the full shared workspace.
step_wrapper = QTokenKvBlockSparsePagedTSWrapper()
step_wrapper.plan(
    num_routes,
    num_qo_heads,
    num_kv_heads,
    head_dim,
    kv_block_size,
    page_size,
    block_topk,
    max_seq_len_kv,
    device=device,
    workspace_buffer=shared_workspace,
    group_size=group_size,
    packed_query=True,
    split_kv=is_decode,
    q_dtype=q_dtype,
    kv_dtype=kv_dtype,
    out_dtype=out_dtype,
)

# 3. Run the same wrapper in every layer with that layer's K/V cache.
#    Layer 0 prepares and validates once; layers 1..N-1 take the fast unchecked path.
for layer_idx, (k_cache, v_cache) in enumerate(layer_kv_caches):
    step_wrapper.run(
        q[layer_idx],
        (k_cache, v_cache),
        block_table,
        indexer_block_ids,
        token_to_request,
        query_positions,
        qo_indptr=qo_indptr,
        out=out[layer_idx],
        validate=False,
    )
```

### CUDA Graph capture and replay

1. **Warm up** each distinct compiled kernel configuration eagerly once on the
   shared workspace (compiling kernels, populating immutable constant caches,
   and leaving the tail control area zeroed).
2. **Plan outside capture** (one `plan()` per capture bucket using
   `packed_query=True` with a caller-owned `qo_indptr` that outlives the graph
   and `workspace_buffer=shared_workspace`).
3. **Capture `run(..., out=out[l], validate=False)`** across all layers. For
   `QTokenKvBlockSparsePagedTSWrapper`, the first `run()` of a freshly planned
   wrapper may run inside capture after warmup: lazy preparation is host-only
   (skips workspace re-zeroing while capturing) when `out` is supplied.
4. **Drop the wrapper after capture** (optional) once all preconditions hold:
   caller owns `shared_workspace`, `out`, `qo_indptr`, and any device-tensor
   global scales, and keeps those tensors alive for the lifetime of the
   captured graph.
5. **Replay** any captured bucket in any order on the same stream. Do not
   execute two plans sharing `shared_workspace` concurrently on different
   streams.

## Shared workspace memory layout (Decode and QToken-sparse)

Decode and QToken-KV-block-sparse plans share one tail-anchored layout
([`decode/launch.py`](../variants/decode/launch.py)
`make_decode_workspace_layout` / `bind_decode_workspace`):

```mermaid
flowchart LR
  subgraph HEAD["Anchored at offset 0 (per-plan scratch)"]
    MD["QToken metadata<br/>(QToken plans only)"]
    PO["partial O"]
    PS["partial stats"]
  end
  GAP["unused slack"]
  subgraph TAIL["Anchored to buffer end (fixed per-device size, zero at rest)"]
    QO["cu_seqlens_q (256 B)"]
    SK["attention_sinks (256 B)"]
    CT["split_kv_counter<br/>max(2 * max_active_clusters, 64) int32"]
    RO["route_order_counter (256 B)"]
  end
  MD --> PO --> PS --> GAP --> QO --> SK --> CT --> RO
```

- Every plan on a device reserves the **exact same** tail control block size
  (`768 + align_up(max(2 * max_active_clusters, 64) * 4, 256)` bytes).
- Kernels that do not read `split_kv_counter` (non-split plans, cluster-SMEM
  reduction, and standalone TaskManager reducers) bind a `(1, 1, 1)` view
  inside that same fixed reserve so they never shift the tail offsets.
- QToken plans pass `workspace_bytes[attention_workspace_byte_offset :]` to
  `bind_decode_workspace`, so the tail control area lands at the exact same
  bytes of `shared_workspace` regardless of the plan's metadata prefix size.
- Therefore any buffer of size `>= max(plan_bytes)` guarantees that no plan's
  metadata or split partials overlap the shared tail control area.
- Eager preparation zeroes the entire tail block in one slice
  (`decode_workspace_state_slice`) and every kernel restores the counters it
  touches to zero before exiting.

## Family alignment summary

| Family | Scalar size query | Shared max-size bound | Caller `workspace_buffer` | Per-layer K/V reuse | Drop wrapper after capture |
| --- | --- | --- | --- | --- | --- |
| **Context (paged)** | None (0 B) | None (0 B) | Not needed | Yes | Yes (with explicit `out` and caller-owned scales) |
| **Context (contiguous)** | `get_prims_ts_batch_prefill_workspace_size` (0 B for dense/causal/SWA) | Monotonic in `(B, Sq, Skv)` | `plan(..., workspace_buffer=...)` | Yes | Yes (with caller `workspace_buffer` for VC/Sage/variable-window and explicit `out`) |
| **Paged decode** | `get_prims_ts_batch_decode_workspace_size` (`packed_query=True` supported) | `get_prims_ts_batch_decode_max_workspace_size` | `plan(..., workspace_buffer=...)` | Yes (`BatchDecodePagedTSWrapper` & `PrimsTSBatchDecodePlan`) | Yes (with caller `workspace_buffer`, explicit `out`, and `seq_lens_kv` passed to `run()`) |
| **QToken-KV-block sparse** | `get_q_token_kv_block_sparse_workspace_size` (tensor or scalar form) | `get_q_token_kv_block_sparse_max_workspace_size` (pass `max_num_routes=max_num_tokens` for arbitrary non-greedy `qo_indptr`) | `plan(..., workspace_buffer=...)` | Yes (K/V passed per `run()`) | Yes (with `packed_query=True`, caller `qo_indptr`, explicit `out`) |
| **Block sparse** | `get_prims_ts_block_sparse_workspace_size` | Monotonic in `(B, Sq, Skv, max_blocks_per_row)` | `plan(..., workspace_buffer=...)` | Yes | Yes with caller `workspace_buffer` and explicit `out` (with wrapper-owned scratch, keep wrapper alive until graphs are destroyed, then call `release_captured_plans()`) |
| **Dense MLA decode** | `get_prims_ts_batch_mla_decode_workspace_size` | `get_prims_ts_batch_mla_decode_max_workspace_size` | `plan(..., workspace_buffer=...)` | Yes | Yes (with caller `workspace_buffer` and explicit `out`) |
| **Sparse MLA decode** | `get_prims_ts_sparse_mla_decode_workspace_size` | Non-monotonic across split-KV cutoffs: reuse one fixed-capacity plan or take `max(...)` over every capture bucket | Constructor `BatchSparseMLADecodePagedTSWrapper(workspace)` | Yes | Yes (with caller `workspace` and explicit `out`; empty-source/sink constants cached per device) |

## Remaining caveats

- **Fixed-Q QToken plans (`qo_indptr=None`)** still retain plan-derived Q
  offsets, so their wrapper must outlive captured graphs; prefer
  `packed_query=True` with caller-owned `qo_indptr` (which also supports `G=1`).
- **Decode `plan(..., seq_lens_kv=...)`** copies host sequence lengths onto a
  plan-owned device tensor; pass `seq_lens_kv` to `run()` for stateless
  capture.
- **`VCAttentionPreprocessor`** caches per-shape permutation/centroid state
  without a layer key; keep one preprocessor per layer when using VC-Attention
  across same-shape layers.
- **Cross-family arena isolation:** Decode and QToken share a tail-anchored
  zero-at-rest control block; do not interleave Context, Block-Sparse, or MLA
  launches on that same buffer without re-zeroing the Decode/QToken tail.
