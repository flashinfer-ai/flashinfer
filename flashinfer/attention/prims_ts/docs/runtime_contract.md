# PrimTS runtime contract

These rules apply to every PrimTS attention family. The family guides
([context](../variants/context/README.md), [decode](../variants/decode/README.md),
[MLA decode](../variants/mla_decode/README.md), [block sparse](../variants/block_sparse/README.md),
[QToken-KV-block sparse](../variants/q_token_kv_block_sparse_metadata/README.md),
[Sage](../variants/sage/README.md), [VC-Attention](../variants/vc_attention/README.md)) link here
instead of repeating them.

## Plans and ownership

`plan()` takes the model configuration, the exact batch size and the Q/KV
bounds. It selects a cached policy, compiles or loads the kernels, and binds
workspace. `run()` uses that prepared state with live tensors and metadata; it
never selects a policy or compiles. The exception is QToken-KV-block sparse
attention, whose first eager `run()` binds the tensor ABI, compiles and
initializes scratch; run it once outside capture. Replan when the planned shape or capacity
contract changes. Live K/V lengths that grow within the planned capacity do
not need a new plan.

- CPU policy resolvers and compiled-callable lookups use `functools.cache`, so
  equivalent plans across layers share selection and compiled code.
- Each wrapper holds one prepared state and owns its resource bindings. There
  is no shared multi-key GPU-binding cache.
- One wrapper serves one ordered lane. Concurrent streams or concurrent graph
  replays need separate wrappers and separate workspaces.

## Workspace

| Family | Workspace | Size query | Initialization |
| --- | --- | --- | --- |
| Context | None for paged / dense / causal / SWA; optional caller arena for contiguous VC, Sage, or variable-window scratch | `get_prims_ts_batch_prefill_workspace_size` | Not required |
| Paged decode | Caller or plan-allocated byte arena | `get_prims_ts_batch_decode_workspace_size`, `get_prims_ts_batch_decode_max_workspace_size` | Control area must be zero before the first launch |
| QToken-KV-block sparse | Caller arena passed to `plan()`: route metadata and decode scratch in disjoint regions | `get_q_token_kv_block_sparse_workspace_size`, `get_q_token_kv_block_sparse_max_workspace_size` | Zero the buffer once for shared workspaces, or let the first eager `run()` zero the tail control area |
| Block sparse | Optional caller or plan-allocated route + Sage scratch arena | `get_prims_ts_block_sparse_workspace_size` | Not required |
| Dense MLA | Split-KV scratch | `get_prims_ts_batch_mla_decode_workspace_size`, `get_prims_ts_batch_mla_decode_max_workspace_size` | Not required |
| Sparse MLA | Split-KV scratch; plans with the SM107 row-persistent schedule add a 4-byte row counter | `get_prims_ts_sparse_mla_decode_workspace_size` (takes the `plan()` arguments) | Not required: `run()` zeroes the row counter before each row-persistent launch |

A workspace is a contiguous `torch.int8` or `torch.uint8` CUDA tensor on the
plan device, 32-byte aligned and at least the queried size. Pass the same
geometry and dtypes to the size query and to `plan()`. Caller scratch can go
straight to `plan()` without a query; without one, planning allocates exactly
the selected layout. Output, LSE and workspace must be disjoint from each other
and from every input. Overlap is a caller precondition and is not checked.

### Decode arena

The decode arena ([`decode/launch.py`](../variants/decode/launch.py)
`make_decode_workspace_layout` / `bind_decode_workspace`, sections from
[`common/workspace.py`](../common/workspace.py)) puts the split-KV partial
outputs and their FP32 statistics at offset 0. The zero-at-rest control area
(query offsets, sink slot, split-completion counters, route-order counter) is
laid out last with a fixed per-device counter reserve and anchored to the end of
the buffer, whatever its size. Every section starts on a 256-byte boundary.

```mermaid
flowchart LR
  subgraph HEAD["From offset 0"]
    PO["partial O<br/>one row per split slot"]
    PS["partial statistics<br/>FP32 LSE"]
  end
  GAP["unused bytes<br/>when the buffer is larger"]
  subgraph TAIL["Anchored to the buffer end, zero at rest"]
    QO["Q offsets"]
    SK["sink slot"]
    CT["split counters<br/>at least 2 x max active clusters"]
  end
  PO --> PS --> GAP --> QO --> SK --> CT
```

- Partials are 16-bit (the output dtype, or BF16/FP16 for FP8 output). The
  standalone reducer reads one log2-LSE per row; the fused and cluster
  reducers keep two FP32 values per row.
- The counter reserve is at least two device waves of logical Q CTAs, so plans
  that share one buffer keep the control area at the same bytes.
- The fused reducer's completion counter wraps back to zero after the last
  split arrives, so launches leave the control area zero.

Initialization rules:

- `BatchDecodePagedTSWrapper.plan()` zeroes the control area unless
  `initialize_workspace=False`, which hands that duty to the caller.
- `batch_decode_with_paged_kv_cache` with a caller `workspace_buffer` does not
  zero it. Zero it before the first launch, and re-zero whenever you switch to
  a smaller slice, a different buffer extent, or an incompatible attention
  family (such as Context, Block-Sparse, or MLA) that may overwrite the tail
  control area.
- Decode and QToken plans for one device may share one unchanged full buffer of
  at least the largest queried size (`get_prims_ts_batch_decode_max_workspace_size`
  or `get_q_token_kv_block_sparse_max_workspace_size`): zero the whole buffer
  once, pass the same full tensor (not slices) to every plan, and launch them
  on one stream.

## `validate=False` obligations

`validate=True` checks structure and values, and reads per-run metadata back
to the host. `validate=False` treats every argument as a trusted binding: no
metadata validation and no device-to-host synchronization. Scale argument
types and metadata are checked in both modes.

Block sparse is the exception: `BlockSparseTSWrapper.run(validate=True)` and
`BlockSparsePagedTSWrapper.run(validate=True)` check tensor structure, not
routing values. An out-of-range block ID passes validation and reaches the
GPU, so block-sparse callers guarantee routing values in both modes (see
[block sparse](../variants/block_sparse/README.md)). The one-shot calls
that take BSR routes add one value check: `block_sparse_attention_with_paged_kv_cache`
always, and `block_sparse_attention` with `sparse_format="bsr"`. A GPU inspector
validates the BSR rows (canonical rows of in-range block IDs; for paged K/V also
`seq_lens_kv` and the live page IDs in `block_tables`) and copies a small fixed
summary to the host. Contiguous bitmask mode sizes its plan from the structural
bound and dense mode has no routes, so neither inspects values; bitmask contents
(`exact_block_bits`) and `kv_valid_bits` are never inspected.

With `validate=False` the caller guarantees:

- shapes, dtypes, strides, alignment and devices match the plan;
- page IDs index the cache, offsets are monotonic and within bounds, and live
  lengths stay within the planned capacity;
- causal per-request Q lengths do not exceed their K/V lengths;
- output, LSE and workspace do not alias inputs or each other;
- every bound tensor stays alive until the launch or replay finishes.

Omitted run bounds then default to the plan capacities. Update live metadata
only between completed launches or replays.

## CUDA graphs

1. Plan and run once with `validate=True` outside capture. Warm up every scale
   type signature you will capture.
2. Capture `run()` with `validate=False` and caller-supplied output (and LSE,
   when enabled). One-shot decode capture also needs `workspace_buffer`,
   `max_kv_len` and, for packed Q, `max_q_len`.
3. Replay runs the captured GPU work without Python planning or dispatch.
   Change metadata, scale and sink contents in place between replays; keep
   addresses, shapes, dtypes and owners alive.
4. Replanning invalidates graphs captured from the previous plan. Let earlier
   launches and replays finish before you replan.

## Programmatic dependent launch

Every planning and one-shot entry point takes `enable_pdl`, as does the
VC-Attention preparation. It launches the PrimTS kernels of a run with
programmatic dependent launch (PDL): a kernel may start while the grid ahead of
it on the stream finishes, and it waits for that grid in-kernel before it reads
memory an earlier grid may write, including device
[global scale operands](#global-scale-operands). `None` (default) enables it on
devices that support PDL; `False` keeps plain stream ordering. The flag is fixed
when the plan is built (the CuTe DSL kernels compile it in), so wrappers take it
in `plan()`; it changes neither kernel selection nor workspace sizes. Split FMHA
decode launches (`BatchDecodePagedTSWrapper`, `batch_decode_with_paged_kv_cache`,
`prepare_prims_ts_batch_decode_with_kv_cache`) whose reduction is fused into
attention or runs across a cluster keep plain stream ordering, and the
synchronous inspection of the block-sparse one-shot APIs is a plain launch. So
is the MLA neutral-row writer that context parallelism (`cp_world > 1` with
`zero_empty_rows`) runs before attention: stream order covers its reads, and
the attention grid's entry wait covers its stores. A sparse MLA `run()` that
uses the SM107 row-persistent schedule zeroes its workspace row counter and
launches that kernel with plain stream ordering.

## Global scale operands

Each global scale accepts either a positive finite Python number or a
contiguous CUDA FP32 tensor of shape `()` or `(1,)` on the attention device
([`common/scales.py`](../common/scales.py)). Validation never reads tensor
contents, so keeping them positive and finite is the caller's job. QK scales
use natural-exponential units; the conversion to base 2 is internal.

| Family | Global operands | QK default |
| --- | --- | --- |
| Context (contiguous and paged) | `softmax_scale`, `output_scale` | `1 / sqrt(D)` |
| Paged decode (wrapper, prepared plan, one-shot) | `softmax_scale`, `output_scale` | `1 / sqrt(D)` |
| QToken-KV-block sparse | `sm_scale`, `v_scale` | `1 / sqrt(D)` |
| Block sparse (contiguous and paged) | `sm_scale`, `output_scale` | `1 / sqrt(D)` |
| Dense MLA | `softmax_scale`, `output_scale` | 1 |
| Sparse MLA | `softmax_scale`, `output_scale`; `kv_cache_scale` for a per-tensor FP8 primary pool | `1 / sqrt(query_width)` |

- Output multipliers and sparse storage descales default to 1. The output
  multiplier scales the whole attention result, including any restored Sage V
  mean, and never changes LSE.
- Pass defaults to `plan()` (or the prepared-plan constructor). Their types
  pick the kernel signature independently: float/float, float/tensor,
  tensor/float or tensor/tensor. Only types specialize compiled code; values
  and tensor addresses are runtime arguments.
- `run()` with `None` inherits the planned operand. An override must keep the
  planned type; replan to change it. One-shot calls infer types from the
  operands supplied.
- FP8 dequantization is composed by the caller: the effective QK scale is
  `attention_scale * q_scale * k_scale`, and the output scale includes
  `v_scale`. A GPU quantizer can write these products into the scale tensors;
  attention reads them in stream order (under PDL, after its in-kernel wait)
  without a host readback.
- A captured graph keeps the float values and tensor addresses seen at
  capture. Update tensor contents in place before replay. Replacing a tensor or
  changing a Python float affects only later eager launches or new captures.
- The plan keeps references to its default scale tensors; the caller keeps any
  tensor passed as a run-time override.
- Sage/VC block and channel scales, NVFP4 block scales and the MLA output
  quantization buffer `out_scale` are separate contracts (see their guides).

## Final softmax statistics and attention sinks

Context, dense FMHA decode and dense MLA decode plans take
`lse_mode="none"` (default) or `"base2"`. Base 2 matches FlashInfer FMHA and
cascade statistics.

- Enable LSE in `plan()`, then pass `return_lse=True` to get `(output, lse)`.
- `lse` is a compact CUDA FP32 tensor shaped like the query without its last
  dimension. A supplied buffer is written whenever the plan enables LSE, even
  with `return_lse=False`; an omitted one is allocated.
- LSE excludes output scaling and removes the internal FP8 probability
  amplification. Split scratch stays base 2 until the final store.
- Sparse MLA keeps its own `return_lse` contract: natural-log QK LSE before the
  attention-sink contribution. An empty sparse row writes zero output and
  `-inf` LSE.

Context and dense FMHA decode plans also accept `use_attention_sinks=True`;
every `run()` then binds `attention_sinks`, a compact CUDA FP32 `[Hq]` vector
of natural-log sink logits after QK scaling. A sink adds denominator mass and
contributes no value. Values must be finite or `-inf`; validation checks only
tensor metadata. The final stable merge happens once, after any split
reduction and before output rounding, and the returned LSE includes the sink.
Sink values may change between completed graph replays. Sparse MLA uses the
same `attention_sinks` / `use_attention_sinks` names; its LSE contract is above.

## Split-KV policy

Split counts are automatic and private. No count, ceiling or count tensor is
public. Paged decode and QToken-KV-block sparse attention take
`split_kv=False` (in their workspace-size queries, `plan()`, the prepared
decode entry point and the one-shot calls), which forces nonsplit execution
and must match between the size query, planning and launch. MLA decode and
block sparse have no `split_kv` argument and choose splits automatically.

- **Fanout.** Splits fill otherwise idle SM slots of one wave while keeping at
  least two KV loop iterations per split
  ([`decode/kernel/selection.py`](../variants/decode/kernel/selection.py)). The
  physical SM count is the ceiling.
- **Runtime count.** The fanout is a runtime operand of the producer and
  reducer. GMEM split plans prepare capacity for the SM count; compact partials
  are packed by the runtime fanout, so changing the count within capacity
  reuses every compiled callable, including the reducer. Inactive slots and
  cluster ranks contribute neutral state.
- **Exceptions.** Cluster-SMEM plans use the fanout as their capacity (it is
  the cluster size). Grids whose `batch * Q CTAs` exceed CUDA's grid-Z limit
  keep an exact-fanout launch.
- **Page IDs.** When the KV bound and runtime count guarantee that a CTA's
  instruction-aligned span fits in 32 page IDs, dense FMHA keeps one
  CTA-relative page window through K and V; longer spans use the staged
  pipeline. The choice is made inside the compiled launcher and does not affect
  workspace size.

### Reducer choice

FMHA decode tries reducers in a fixed order
([`common/split_kv_mode.py`](../common/split_kv_mode.py)) and takes the first
one the plan supports:

```mermaid
flowchart TD
  S{"Fanout > 1?"}
  S -- no --> D["Direct: no reduction"]
  S -- yes --> C{"Cluster-SMEM eligible?<br/>head dim 64/128/256, TileQ 8/16/32,<br/>2 to 16 splits, DSMEM budget"}
  C -- yes --> W{"All clusters fit<br/>one resident wave?<br/>(retry with fewer splits)"}
  W -- yes --> CL["Cluster-SMEM reduction<br/>inside the decode kernel"]
  W -- no --> SP{"Standalone reducer<br/>supported?"}
  C -- no --> SP
  SP -- yes --> ST["Standalone GMEM reducer kernel"]
  SP -- no --> FU["Fused GMEM reduction<br/>last-arriving split CTA reduces"]
```

- Cluster-SMEM also requires the SwapsMmaAb variant, no persistent scheduler,
  and either single-token ungrouped Q or complete-token grouped Q. Residency is
  checked with the real cluster size; when no smaller split count fits one
  wave, selection falls back to the standalone reducer.
- The standalone reducer ([`decode/kernel/reduction.py`](../variants/decode/kernel/reduction.py))
  picks its schedule from the split count (2-4, 5-16, 17 and more) and merges
  the sink denominator before writing the output.
- Plans with attention sinks or sliding windows skip this search; a sink plan
  that splits keeps the fused reducer.
- MLA uses the same ordering: the 1CTA kernel tries cluster-SMEM and then the
  standalone reducer; the 2CTA kernel uses the standalone reducer. MLA 2CTA
  sizes split scratch from its capacity (1, or the SM count).

## Quantized output

Context plans (`BatchPrefillTSWrapper`, `BatchPrefillPagedTSWrapper` and their
one-shot APIs) and FMHA decode plans (`BatchDecodePagedTSWrapper`,
`batch_decode_with_paged_kv_cache`) can write a block-scaled output. The
pair `(out_dtype, out_scale_dtype)` selects the format: wrapper plans take
`plan(out_dtype=..., out_scale_dtype=...)`, and one-shot calls take the scale
dtype from their `out_scale` buffer, inferring `out_dtype` from it when
omitted. `out` keeps the usual output shape, and `out_scale` holds one scale
per `sf_vec_size` channels of the `[tokens, Hq * Dv]` view of `out`. `tokens`
is `B * Sq`, `total_q`, or `B` for single-token decode.

| `out_dtype` | `out_scale_dtype` | Format | `sf_vec_size` |
| --- | --- | --- | --- |
| `torch.float8_e4m3fn` | `torch.float8_e8m0fnu` or `torch.uint8` | MXFP8 (UE8M0 scales) | 32 |

`uint8` scales hold the same UE8M0 bytes, as `mxfp8_quantize` returns and
`mm_mxfp8` takes them; both spellings share compiled kernels. The formats are
listed in [`common/quant_output.py`](../common/quant_output.py) (host) and
[`device/quant_output.py`](../device/quant_output.py) (device recipes).

MXFP8 follows trtllm-gen's `MxE4m3` FMHA output recipe, the OCP MX shared
exponent, after `output_scale` and any attention sink apply:

```text
scale = 2 ** (floor(log2(amax)) - 8)        per 32-channel block
data  = cvt.rn.satfinite.e4m3(value / scale)
```

A block's largest value lands in `[256, 512)` and saturates at 448, which
clips it by up to 12.5%; `mxfp8_quantize` instead rounds the scale up and
never clips. An all-zero block stores exponent byte 0.

Scales use the 128x4 swizzled layout of
`mxfp8_quantize(..., is_sf_swizzled_layout=True)`: a buffer of
`round_up(tokens, 128) * round_up(Hq * Dv / sf_vec_size, 4)` one-byte scales,
so an MXFP8 attention output feeds `mm_mxfp8` directly:

```python
mm_mxfp8(
    out.view(tokens, -1),
    weight,
    out_scale.view(torch.uint8).view(-1),
    weight_scale,
    ...,
)
```

`mm_mxfp8` takes `uint8` scales as a flat swizzled buffer (it reads a rank-2
scale tensor as the linear layout), while attention returns E8M0 scales and a
caller's buffer in its original shape, hence the two views. Padding rows and
columns are not written, and inactive decode requests leave their output rows
and scale bytes untouched.

`run(..., out_scale=None)` allocates a flat buffer of the planned
`out_scale_dtype`. A caller buffer is any contiguous tensor of that dtype and
size (for example the 2-D padded view) and is returned as given. Runs return
`(out, out_scale)`, or `(out, out_scale, lse)` with `return_lse=True`. Capture
CUDA graphs with caller `out` and `out_scale` and `validate=False`.

| Kernel | Inputs | Implementation |
| --- | --- | --- |
| Context | Every combination with a 16-bit or E4M3 output, except MXFP8 Q/K, Sage and VC plans (16-bit outputs) | The correction epilogue owns one O row per thread: it quantizes each scale block in registers, stages the data for the TMA store, and writes the row's scales. |
| FMHA decode | Every combination with a 16-bit output | The plan is the FP16 (FP16 Q) or BF16 output plan, with the same policy, workspace and split-KV partials. Only the final stores quantize: Keeps and KV256 tails per lane, the Swaps staged copy, the Q48+ Swaps band drain and the fused, cluster and standalone split-KV reducers per scale block of adjacent 8-channel fragments. `output_scale` applies in FP32 before the block scale is chosen: Swaps stages O in the carrier without it, and standalone split-KV partials are BF16, so an FP16 carrier cannot overflow. Prepared plans (`prepare_prims_ts_batch_decode_with_kv_cache`) keep their 16-bit/E4M3 outputs. |

`fi_trace` templates do not describe quantized outputs yet.

## Compile cache

All families compile through [`compile_cache.py`](../compile_cache.py), which
uses FlashInfer's persistent CuTe DSL object cache
([`flashinfer/jit/cute_dsl_core.py`](../../../jit/cute_dsl_core.py)).

- **Key.** The hash covers the static kernel specification (compile options,
  configuration, dtypes, scale types) and the physical GPU capability. The
  device index is excluded, so ranks on equivalent GPUs share artifacts.
  Specifications that cannot be encoded stably skip the disk cache.
- **Invalidation.** A change to any `*.py` file under `prims_ts/`, the compile
  target, or the installed DSL stack (CuTe DSL, TVM-FFI, PyTorch, Python ABI)
  invalidates the module directory.
- **Location.** Objects and `meta.json` live under
  `~/.cache/flashinfer/<flashinfer-version>/<cuda-archs>/cached_ops/prims_ts_<family>_<compile-arch>_cute_dsl/`,
  where `<family>` is `context`, `decode`, `mla_decode`, `block_sparse` or
  `vc_prepare`. For example, FlashInfer 0.7.2 on a GB300 stores decode kernels
  in `~/.cache/flashinfer/0.7.2/103a/cached_ops/prims_ts_decode_sm103a_cute_dsl/`.
- **Overrides.** `FLASHINFER_WORKSPACE_BASE=/path` moves the cache under
  `/path/.cache/flashinfer/`. `FLASHINFER_CUTE_DSL_DISABLE_CACHE=1` compiles
  in process without disk persistence.
- **In-process caches.** Occupancy probes run once per device and cluster
  size in each process. Sage scale preparation compiles in process only.
- **C++ QToken metadata kernel (`flashinfer-jit-cache` AOT).** Unlike the
  CuTe DSL attention kernels above, the C++ QToken-KV-block-sparse metadata
  module (`prims_ts_q_token_kv_block_sparse_metadata_head_aware`,
  [`flashinfer/jit/q_token_kv_block_sparse_metadata.py`](../../../jit/q_token_kv_block_sparse_metadata.py))
  uses `JitSpecNvcc` and is registered in [`flashinfer/aot.py`](../../../aot.py)
  for `sm100`, `sm103`, and `sm107` (`sm100a`/`sm103a` provider wheels on
  CUDA 12.9/13.0, plus `sm107a` on CUDA 13.4+). With a matching
  `flashinfer-jit-cache` wheel installed, it loads the precompiled `.so`
  directly (including under `FLASHINFER_DISABLE_JIT=1`), unwrapping
  heterogeneous AOT proxies once at plan time for the target device. Without a
  matching AOT wheel, `JitSpecNvcc` builds and caches it under
  `FLASHINFER_JIT_DIR` (opt into DWARF lineinfo via `FLASHINFER_JIT_LINEINFO=1`).

Print the resolved `cached_ops` directory with:

```bash
python -c 'from flashinfer.jit import env; print(env.FLASHINFER_JIT_DIR)'
```

Plan (and so compile) before CUDA graph capture.
