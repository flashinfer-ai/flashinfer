# QToken-KvBlock-Sparse attention

QToken-KvBlock-Sparse attention consumes a per-query indexer's top-k logical
K/V-block IDs directly. A CUDA C++ metadata kernel turns those IDs into dense
physical page locators (plus, for grouped queries, per-page query-membership
masks), and the [decode kernel](../decode/README.md) then attends over them.
It is a front end over the decode kernel, chained to it with programmatic
dependent launch (PDL).

## Example

```python
import torch
from flashinfer.attention.prims_ts import (
    QTokenKvBlockSparsePagedTSWrapper,
    get_q_token_kv_block_sparse_workspace_size,
)

device, dtype = torch.device("cuda"), torch.bfloat16
B, Hq, Hkv, D = 2, 16, 1, 128
kv_block_size, page_size, block_topk, max_seq_len_kv = 4, 16, 8, 256
pages_per_request = max_seq_len_kv // page_size

# Fixed Q: [B, Nq, G, Hq, D] with one query group of one token per request.
q = torch.randn(B, 1, 1, Hq, D, dtype=dtype, device=device)
k = torch.randn(B * pages_per_request, Hkv, page_size, D, dtype=dtype, device=device)
v = torch.randn_like(k)
block_table = torch.arange(B * pages_per_request, dtype=torch.int32, device=device).view(B, -1)
seq_lens = torch.tensor([256, 100], dtype=torch.int32, device=device)
# Indexer output: distinct completed-block IDs per query token, [T, block_topk].
indexer_block_ids = torch.arange(block_topk, dtype=torch.int32, device=device).repeat(B, 1)

workspace = torch.empty(
    get_q_token_kv_block_sparse_workspace_size(
        q, k, block_table, block_topk=block_topk, max_seq_len_kv=max_seq_len_kv,
        kv_block_size=kv_block_size,
    ),
    dtype=torch.uint8, device=device,
)
wrapper = QTokenKvBlockSparsePagedTSWrapper()
wrapper.plan(
    B, Hq, Hkv, D, kv_block_size, page_size, block_topk, max_seq_len_kv,
    device=device, workspace_buffer=workspace, q_dtype=dtype,
)
out = wrapper.run(q, (k, v), block_table, indexer_block_ids, seq_lens=seq_lens)
```

| API | Use |
| --- | --- |
| `QTokenKvBlockSparsePagedTSWrapper` | `plan()` fixes capacity outside capture; `run()` rebuilds routes from live indexer output |
| `get_q_token_kv_block_sparse_workspace_size` | Bytes for one plan's route metadata plus disjoint attention scratch (tensor or scalar form) |
| `get_q_token_kv_block_sparse_max_workspace_size` | Upper-bound shared workspace bytes across group sizes, route counts, and split-KV regimes |
| `q_token_kv_block_sparse_attention_with_paged_kv_cache` | Eager plan-plus-run; not capturable; infers `page_size` from the cache |
| `suggest_q_token_kv_block_sparse_group_size`, `validate_q_token_kv_block_sparse_group_size`, `make_q_token_kv_block_sparse_qo_indptr` | Group-size helpers, exported from `prims_ts.decode` |

## Support matrix

| Feature | Support |
| --- | --- |
| GPU | SM100a, SM103a, SM107a; PDL handoff under `enable_pdl` (default on where supported) |
| Q | Packed `[total_q, Hq, D]` with Int32 `qo_indptr` routes, or fixed `[B, Nq, G, Hq, D]` (plan `batch_size = B * Nq`) |
| Indexer IDs | Int32 `indexer_block_ids` `[total_q, block_topk]` (shared pattern, default) or `[total_q, Hkv, block_topk]`, last dim contiguous |
| K/V cache | Separate HND `(K, V)` `[num_pages, Hkv, page_size, D]` or transposed NHD views (NVFP4 `prims/` supports both compact HND and compact NHD); dense Int32 `block_table[num_requests, max_storage_pages]` |
| `kv_block_size` | 4, 8, 16, 32, 64, 128 (semantic indexer block) |
| `page_size` | Positive multiple of 4; blocks may cross pages, resolved per fragment of `gcd(kv_block_size, page_size)` tokens |
| Head dim | 64, 128, 192, 256 |
| Dtypes | Matching FP16 or BF16 Q/K/V/O; FP8-E4M3 Q/K/V with FP16/BF16 O; D256 NVFP4 K/V (`torch.uint8`) with BF16 or FP8 Q and BF16 O; D256 BF16 Q with FP8-E4M3 K/V and BF16 O |
| `group_size` G | 1-8, 16, 32 with `G * Hq/Hkv <= 128`; G16/G32 need packed Q and fragments of at most 16 tokens |
| Mask | Causal, no sliding window |
| Tiles | KV128; Swaps up to Q32 rows, Keeps Q64/Q128 |
| Scales | `sm_scale` (default `1/sqrt(D)`) and `v_scale` (default 1), host float or CUDA FP32 tensor |

NVFP4 K/V comes as `[pages, Hkv, page_size, D/2]` with
`kv_scale_factors=(K_SF, V_SF)` or as interleaved rows
`[pages, Hkv, page_size, D/2 + D/16]`. BF16 Q runs exact BF16 MMA; FP8 Q runs
FP8 MMA on K/V rounded to E4M3. A transform task converts NVFP4 into TMEM
(Swaps) or into SMEM K/V tiles (Keeps). The policy takes Keeps for BF16 Q,
for G > 8 or more than 32 rows per KV head, and for FP8 Q with G >= 5 or more
than 16 rows. Calls that satisfy the full eligibility rules in
[`supports_nvfp4_prims`](prims/config.py) (including BF16 Q, D256 NVFP4 K/V,
`kv_block_size = 4`, `page_size % 4 == 0`, compact HND or NHD, and
`count_current_block_in_topk = True` for direct G1) dispatch from
[`decode/launch.py`](../decode/launch.py) to the dedicated 16-warp `tcgen05`
kernel in [`prims/`](prims/README.md); ineligible calls fall back to the
`TaskManager` decode kernel. For split-KV launches, the launcher selects
in-kernel Cluster-DSMEM (`S = 2..8`, and `S = 16` for direct G1), adaptive
water-filling, or ordinary 1-pass L2 reduction (for eligible `S > 8` up to
`32`); non-split launches write outputs directly without a reducer.

D256 also accepts FP8 E4M3 K/V (`torch.float8_e4m3fn`, separate HND caches
`[pages, Hkv, page_size, D]`, no `kv_scale_factors`) with BF16 Q and BF16
output. E4M3 is the second transform-KV storage dtype: every E4M3 value is a
BF16 value, so the task expands each 128-channel E4M3 band of a KV128 tile
(the loader's SW128 band layout, 16 KB) into one BF16 D128-band SMEM stage of
the Keeps recipe, and QK and PV run the BF16 route's MMAs with FP32
accumulation. The sparse policy takes the one-instance Keeps recipe for it,
as for BF16 Q over NVFP4. Against the BF16 route over the upcast cache the
result is bit-identical where that route takes the same recipe (more than
`SWAPS_MAX_ROWS_D256` = 16 Q rows per KV head). With fewer rows that route
takes a Swaps recipe, which rounds intermediate values differently: about
half the output elements then differ, by at most two BF16 ulps of the largest
output in the measured geometries, and both results are about equally close
to the FP32 reference. The caller composes per-tensor FP8 dequantization scales as for FP8
Q/K/V: the K scale multiplies `sm_scale`, the V scale is `v_scale`. The
combination is qualified for fixed queries of at most 64 Q rows per KV head
(one Q64 Keeps tile); FP16 Q, other head dimensions, packed queries and wider
groups are refused by `plan()`.

## Lifecycle and ownership

`plan()` binds the single caller-owned byte workspace and fixes `batch_size`,
`group_size`, head geometry, `block_topk`, `max_seq_len_kv`, dtypes, Q layout
and the split and precision policies. The first `run()` binds the tensor ABI and compiles the
kernels. It may be captured once the same configuration has run eagerly on
the workspace (as in a capture warmup); preparation is then host-only. K/V are
launch arguments, so one preparation serves every layer. Pass the same
`group_size`, `split_kv`, `partial_o_dtype`, `share_pattern_across_kv_heads` and
`count_current_block_in_topk` to workspace sizing and `plan()`.

- `count_current_block_in_topk=True` selects completed blocks and appends the
  current block only while incomplete. False selects up to `block_topk`
  historical blocks and always appends the current block. For query position
  `p`, the first `min(block_topk, (p + int(flag)) // kv_block_size)` IDs must
  be distinct and below that bound.
- Request-aligned fixed Q may pass `seq_lens` (`[B]`, including the `Nq * G`
  queries) instead of `token_to_request` and `query_positions`. Nonpositive
  lengths mark inactive requests.
- `split_kv=False` forces one KV partition and omits ordinary split-KV reduction
  scratch (typical for prefill; NVFP4 persistent Tail-64 wave balancing still
  reserves its bounded 64-route tail scratch); True permits automatic splits
  (typical for decode).
- `tuning=AttentionTuning(softmax_rescale_threshold_log2=0.0)` rebases the
  online softmax on every increase of the maximum. This is also the default
  for `tuning=None`. Positive thresholds defer rescaling in log2 units.
- `partial_o_dtype=torch.float32` retains the normalized output of each split in FP32
  until the standalone reducer writes the final BF16 result. The log2-LSE
  already uses FP32. The partial output buffer uses twice as many bytes.
  Only fixed G1 on SM103 with 16 query heads, 2 KV heads, D256, 4-token
  blocks, 64-token pages, shared indices and separate NVFP4 scales is
  supported. Pass `split_kv=True`. Automatic single-partition launches do
  not need partial outputs. To force a short single-partition plan instead,
  set `split_kv=False` and `partial_o_dtype=None` before capture.
- `run(validate=False)` skips the checks on runs that reuse the prepared plan;
  preparing a plan (e.g. the first run after `plan()`) always validates. Shapes, strides,
  dtypes and alignment must not change (K/V may change page count and
  strides, not contiguity); `qo_indptr` must keep its storage, while Q, K/V,
  `kv_scale_factors`, indexer IDs, tables, per-token metadata and `out` may
  use replacement storage. Scale overrides are still checked.
- One wrapper owns mutable route and split-KV scratch: order its runs on one
  stream. Output and workspace must not overlap any input (unchecked).

[Workspace](../../docs/runtime_contract.md#workspace),
[CUDA graph](../../docs/runtime_contract.md#cuda-graphs),
[global-scale](../../docs/runtime_contract.md#global-scale-operands) and
[split-KV](../../docs/runtime_contract.md#split-kv-policy) rules follow the
[runtime contract](../../docs/runtime_contract.md).

## Dataflow

```mermaid
sequenceDiagram
  participant H as run()
  participant M as Metadata kernel (CUDA C++)
  participant A as Decode attention kernel
  participant R as Split-KV reducer
  H->>M: indexer IDs, block_table, request IDs, positions
  Note over M: one CTA per route, G1 skips this kernel; wait for the preceding grid
  M->>M: write page locators, memberships, seq lens to workspace
  M-->>A: griddepcontrol.launch_dependents after the per-route stores
  Note over M: with a longest-first route order, the last CTA then writes it
  Note over A: init barriers, SMEM, TMEM, then wait
  A->>A: read metadata, attend
  A-->>R: release after task completion and TMEM teardown
  Note over R: init, then wait before reading partials
```

With `enable_pdl`
([programmatic dependent launch](../../docs/runtime_contract.md#programmatic-dependent-launch)),
the metadata kernel, attention and the split-KV reducer are programmatic
dependent launches; `enable_pdl=False` keeps them in stream order. The
metadata kernel waits for the preceding grid before reading its inputs, and
attention's wait covers every metadata store, including a route order the last
metadata CTA writes after its release. The standalone metadata builders launch
without PDL unless the caller passes `enable_pdl`.

G1 routes resolve selected blocks, the causal tail and physical locators
inside attention, with no metadata launch. G2 and wider routes union at most
`G * (block_topk + 1)` selected and tail IDs per route (and per KV head for
independent patterns) with a shared byte/bit map sized by model context, or a
bounded radix sort when the map would exceed shared memory or add CTA waves.
Memberships are stored as four 8-bit masks per Int32 word; eligible
G2-G8/page-4 Keeps routes instead store eight query words per 32-fragment
tile. Nonsplit grids larger than one wave use the CLC persistent scheduler.

## Limitations

- Causal, non-windowed masks only (not implemented).
- NVFP4 K/V only at head dim 256 (hardware/ABI: the transform stages two 128-channel halves of a 144-byte row).
- BF16 Q with interleaved NVFP4 rows on the Swaps recipe needs a CUDA 13.2+ toolkit (hardware/ABI).
- NVFP4 groups wider than 32 rows per KV head need the Keeps recipe (hardware/ABI).
- G16/G32 need packed Q and fragments of at most 16 tokens (hardware/ABI: four blocks per membership word per lane).
- No QK-BF16/PV-FP8 mixed K/V dtypes (not implemented).
- The one-shot API cannot be captured (not implemented).
- The KV-cache writer must zero-fill unused page slots: TMA loads complete fragments and masking does not sanitize NaN/Inf in V (hardware/ABI).

| Validated on | Stack |
| --- | --- |
| B200 (SM100a); GB300 (SM103), including D192 and packed-Q bounds | GB300: PyTorch 26.08, CUDA 13.4, CuTe DSL 4.7.0 |

## Compilation and AOT cache

- **C++ metadata module (`prims_ts_q_token_kv_block_sparse_metadata_head_aware`):**
  Built via `JitSpecNvcc` and registered in [`flashinfer/aot.py`](../../../../aot.py)
  for `sm100`, `sm103`, and `sm107`. Installed `flashinfer-jit-cache` provider
  wheels ship the precompiled `.so` (`sm100a`/`sm103a` on CUDA 12.9/13.0, plus
  `sm107a` on CUDA 13.4+), avoiding runtime `nvcc` and supporting
  `FLASHINFER_DISABLE_JIT=1`; on heterogeneous hosts, plan preparation resolves
  the target device's native module once before launch. Without a matching AOT
  wheel, `JitSpecNvcc` compiles and caches it under `FLASHINFER_JIT_DIR`
  (`FLASHINFER_JIT_LINEINFO=1` opts into `-lineinfo`).
- **CuTe DSL attention kernels:** Continue using FlashInfer's persistent CuTe
  DSL disk cache ([`compile_cache.py`](../../compile_cache.py)); see the
  [runtime contract](../../docs/runtime_contract.md#compile-cache).

## Source map

```mermaid
flowchart TD
  API["__init__.py"] --> META["metadata.py"]
  API --> DPLAN["../decode/plan.py"]
  DPLAN --> PRIMS["prims/ (NVFP4 direct kernels)"]
  META --> GRP["grouping.py"]
  GRP --> POL["selection.py"]
  META --> JIT["flashinfer/jit/q_token_kv_block_sparse_metadata.py"]
  JIT --> CU["csrc/prims_ts_q_token_kv_block_sparse_metadata.cu"]
  CU --> CUH["include/.../q_token_kv_block_sparse_metadata.cuh"]
  DEC["../decode/__init__.py helpers"] --> GRP
```

| File | Owns |
| --- | --- |
| [`__init__.py`](__init__.py) | Wrapper, workspace-size and one-shot APIs |
| [`metadata.py`](metadata.py) | Workspace layout, plan state, metadata build and launch order |
| [`grouping.py`](grouping.py) | Group legality, decode-config resolution, `qo_indptr` helpers behind the `prims_ts.decode` functions |
| [`selection.py`](selection.py) | Host-only launch selection and group recommendation |
| [`q_token_kv_block_sparse_metadata.py`](../../../../jit/q_token_kv_block_sparse_metadata.py) | `JitSpecNvcc` JIT and SM100/SM103/SM107 AOT spec of the CUDA metadata module (registered in [`aot.py`](../../../../aot.py)) |
| [`prims_ts_q_token_kv_block_sparse_metadata.cu`](../../../../../csrc/prims_ts_q_token_kv_block_sparse_metadata.cu) | TVM-FFI host entry points that check geometry and call the launchers |
| [`q_token_kv_block_sparse_metadata.cuh`](../../../../../include/flashinfer/attention/prims_ts/q_token_kv_block_sparse_metadata.cuh) | Metadata kernels, their launchers and the PDL release |
| [`direct_sparse_metadata.py`](../decode/kernel/device/direct_sparse_metadata.py) | G1 metadata resolved inside attention |
| [`prims/`](prims/README.md) | Direct CuTe-DSL + primitives NVFP4 attention kernels (`config.py`, `ptx_intrinsics.py`, `kv_loader.py`, `kv_transform.py`, `split_kv_reduce.py`, `nvfp4_tcgen05_kernel.py`, `launch.py`) |

## Tests

```bash
pytest -q tests/attention/test_attention_ts_q_token_kv_block_sparse_metadata.py
pytest -q tests/attention/test_attention_ts_decode.py -k q_token_kv_block_sparse
```
