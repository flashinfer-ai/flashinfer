# CuTe DSL MegaMoE sources

The provider snapshot follows its source layout. Blackwell and Rubin
block-scaled inference use `sources/`. Blackwell BF16 activations with BF16 or
MXFP8 weights and Hopper use `pre_unification/`. FlashInfer adapters live under
`flashinfer/moe_ep/shims/<sm>/cutedsl_megamoe/`.

```text
cutedsl_megamoe/
├── __init__.py
├── sources/
│   ├── communication/
│   ├── helpers/
│   └── kernel_src/
│       ├── blackwell/inference/{mega,genphase}/
│       ├── rubin/inference/mega/
│       └── schedulers/
└── pre_unification/
    ├── common/
    ├── comm/
    ├── moe_nvfp4_swapab/
    ├── moe_bf16_glu/
    ├── moe_mxfp8_bf16_glu/
    ├── moe_hopper_bf16/
    └── moe_hopper_fp8/
```

## Source and export

The source base is `bdd3f1ee86c8d7d03fe6f0a36533beeea7c4d5fd`. The composed source tree is
`020ada5ef8eed070bfe7121b5e52b117e06fc1d5`; it includes the retained FlashInfer changes described below.
The exporter SHA-256 is `af1e19aaf36495f170dff6a90b2d76b5ebae21adfc390fddf8ad5ddc41e43e13`.
`export_manifest.json` records the entry points, direct adapter requirements,
release-patch checksum and final Python file hashes. Its architecture sections
identify the primary kernel paths; backend capability checks determine which
additional devices an implementation admits.

| Source component | Kernel paths | Adapter |
| --- | --- | --- |
| Blackwell standard and GenPhase | `sources/kernel_src/blackwell/inference/` | `shims/sm100/cutedsl_megamoe/sources/` |
| Blackwell BF16/BF16 and BF16/MXFP8 | `pre_unification/moe_{bf16_glu,mxfp8_bf16_glu}/` | `shims/sm100/cutedsl_megamoe/pre_unification/` |
| Rubin standard and GenPhase | `sources/kernel_src/rubin/inference/mega/` | `shims/sm107/cutedsl_megamoe/` |
| Hopper BF16, FP8 and hybrid FP4 | `pre_unification/moe_hopper_{bf16,fp8}/` | `shims/sm90/cutedsl_megamoe/` |

All four components currently use the source base above. Shared runtime files
under `sources/helpers/`, `sources/communication/`, `pre_unification/common/`
and `pre_unification/comm/` have one physical copy and one hash inventory.
The scheduler, epilogue and reducer modules under `pre_unification/moe_nvfp4_swapab/`
also have consumers outside their containing directory. A partial refresh must
preserve the other components' pins and check every affected consumer.

From the provider checkout containing the recorded source patches, export the
selection in the manifest. Set `FI_EXPORT_MANIFEST` to this manifest and
`FI_EXPORT_STAGE` to an existing staging directory outside the checkout:

```bash
python - <<'PY'
import json
import os
from pathlib import Path
import subprocess
import sys

manifest = json.loads(Path(os.environ["FI_EXPORT_MANIFEST"]).read_text())
destination = Path(os.environ["FI_EXPORT_STAGE"]) / "raw"
subprocess.run([
    sys.executable, "export_src.py", "--kernels", *manifest["kernels"],
    "--modules", *manifest["modules"], "--dst_dir", str(destination),
], check=True)
PY
```

The exporter resolves dependencies, rewrites package imports and generates
lazy entry points. The explicit modules preserve direct adapter requirements,
including fused staging and numerical references. Kernel dependency discovery
cannot infer those callers. The destination must be absent or empty.

Apply the matching release-preparation patch before installation. Its SHA-256
must equal `cleanup_patch_sha256` in the manifest. With `FI_RELEASE_PATCH` set
to that patch's absolute path:

```bash
patch --batch --forward --no-backup-if-mismatch -p1 \
    -d "${FI_EXPORT_STAGE:?}/raw" -i "${FI_RELEASE_PATCH:?}"
```

After release preparation, apply the FlashInfer Blackwell GenPhase patch from
the source export records with the same command, setting `FI_RELEASE_PATCH` to
the GenPhase patch path. In
`sources/kernel_src/blackwell/inference/genphase/token_comm_gen_specialized.py`,
the patch adds `sf_pusher_cta_count` to the positive-value checks in
`GenphaseTokenComm` and removes an obsolete profiling-note reference.

Then apply the FlashInfer EPLB staging patch from the source export records.
The `pre_unification/comm/inputs_process.py` launcher and its NVFP4 and MXFP8
kernels retain the tuple annotations from the export patch. Their base
repacker expects a padding tensor. The FlashInfer-owned BF16 stager
consumes the replica tables.

Apply the selective Rubin Decode update after the retained integration
patches, including the [clamped squared ReLU changes](#clamped-squared-relu).
The update changes Gather-B padding and GenPhase pusher counts and adds proxy
fences to the shared NVLink transport. Before applying the update, check the
two NVLink transport files and the three GenPhase files against their
`selective_base_file_hashes` entries.

Next, apply the staged Rubin prefill update. Check the three Rubin inference
inputs in `selective_base_file_hashes`: the FC12 epilogue, the dedup epilogue,
and the MegaMoE kernel. The `files` entries record the final package hashes.

Apply the selective kernel update of 2026-12-18 after it. The update changes
the Blackwell inference kernels, the Rubin Standard kernel, the NVLink token
communication, the FC1/FC2 schedulers, the top-k reducer and the Hopper BF16
and FP8 kernels, and adds the adaptive dispatch route, dedicated communication
CTAs, optional per-expert operand checks and the Hopper BF16 dispatch. Its
input files are the other entries of `selective_base_file_hashes`. Three parts
of the source are left out. Training and backward-pass code is not vendored. The four
Rubin GenPhase files under `sources/kernel_src/rubin/inference/mega`
(`block_scaled_swap_ab_mega_moe_kernel_gen_specialized.py`,
`token_comm_gen_specialized.py`, `genphase_tail.py` and
`block_scaled_swap_ab_fc12_mainloop_gen_specialized.py`) are not updated. The
source made Decode the only schedule of that kernel and wrote its later
changes to these files for Decode, while the SM107 adapter still selects the
grouped and phase-interleaved schedules. The Hopper heuristic tables keep the
token-bucket fallback for callers that pass only a token count; the source
requires every model dimension.

Two argument checks keep FlashInfer's wording because tests match their
messages. `_MetadataPushRouter` raises "Routing metadata supports at most ..."
before it calls the source's `TokenSrcMetadata.validate_routing_capacity`. The
Blackwell GenPhase `GenphaseTokenComm` raises "pusher_cta_count must exceed
..." and leaves a non-positive `sf_pusher_cta_count` to the positive-field
check; the source combines both into one range check.

The update of 2026-12-18 replaces the five files of the staged Rubin prefill
update with the source's later text. That text has the staged dispatch and
runs the dedup combine on the shared dispatcher. Five FlashInfer differences
from the staged prefill update stay on top of it. Reapply them after a refresh
and update the manifest hashes.

- `fc2_scale_tma` is an opt-in implementation option. The Rubin FC12 epilogue
  and MegaMoE kernel accept it, and the epilogue sets `fc2_sf_use_tma` only
  when the option is set. The kernel raises when the option is set and the
  epilogue cannot store the scales with TMA, and the kernel name takes the
  `_fc2sftma` suffix. The source stores NVFP4 combine scales with TMA whenever
  the local bulk store allows it.
- `QuantImpl.packed_bf16_pairs` selects the packed BF16 pair conversion in
  `nvfp4_combine_quant_regs_in_thread_impl`. `fc2_tma_store_function` sets it
  when it stages the scales for TMA. The source uses that conversion for every
  NVFP4 combine.
- `TokenCommNonDeterministic._validate_configuration` accepts a multistage
  quantized dispatch whose stage depth divides `dispatch_sf_group` when the
  kernel has no dedicated communication CTAs. Before the staged prefill update
  it accepted only depths that are a multiple of the group.
- `TokenCommDedup._order_chunk_bytes_for` caps the order chunk at
  `token_back_chunk_bytes`. The source caps it at `standalone_chunk_bytes`.
- `_validate_fused_token_in_stages` in the Rubin MegaMoE kernel accepts a
  multistage token-in with a token-back push in every token-back mode. The
  source refuses it outside `standalone_warps` unless the combine is dedup,
  and its comment says that only the dedup combine is validated on the
  token-in overlay. `tests/moe_ep/test_sm107_native_communication.py` runs
  `reuse_dispatch_warps` with stage depths (2, 2) and (4, 2) at two ranks on
  Rubin.

After a refresh, run `tests/moe_ep/test_sm107_combine.py`,
`tests/moe_ep/test_sm107_native_communication.py` and
`tests/moe_ep/test_sm107_shared_expert.py` at two and four ranks on Rubin.

The source interleaves the source ranks inside each expert of the token pool
by default (`DEFAULT_POOL_SOURCE_INTERLEAVE = 128` in
`sources/communication/nvlink_domain/token_comm.py`), and FlashInfer keeps
that default. The push CTA computes the interleaved position of a record from
every source's route count for the expert. With the ready-tagged route
exchange described under
[Retained integration changes](#retained-integration-changes) those counts
arrive as `count + 1`, so the push CTA subtracts 1 before it uses them, in
`token_comm.py` and `token_comm_dedup.py`. This is an in-tree change made
after the export (manifest hashes updated); preserve it across future
snapshot refreshes. Without it, the records of an expert that receives routes
from another rank are placed one row too far for each source ahead in the
ring, and the reader waits on the rows left unwritten. After a refresh, run
`tests/moe_ep/test_moe_ep_sm107_block_scaled_mega_multirank.py` and
`tests/moe_ep/test_sm107_shared_expert.py` at four ranks on Rubin: the Rubin
Standard kernel hung in both with the interleave on before this change.

In-tree changes of 2026-12-18 correct options that no FlashInfer shim sets,
and the default of `pool_source_interleave`. They were made after the export
(manifest hashes updated). Preserve them across future snapshot refreshes
until the source has the same corrections.

- `TopkReduce.__call__` in `sources/helpers/topk_reduce.py` keeps the stride
  of `rms_weight`. The source rebuilds the view with unit stride, which reads
  other elements when the caller passes a strided view.
- `TopkReduce._wait_ready` reads the counter of rank r at r strides of
  `ready_flags`. The source reads consecutive elements and can wait on an
  element outside a strided view.
- The Blackwell GenPhase FC12 epilogue passes the FC1 bias to
  `_whole_subtile` by keyword. The source passes it by position, where it
  takes the place of `preload_acc`.
- `_validate_ring_workspace` in the Blackwell Standard MegaMoE kernel refuses
  a ring workspace with a shared expert. The source accepts it and puts shared
  tiles into the block form of the ring, so a shared FC2 tile waits on the
  counter of another block.
- `GenphaseDecodeFc12Scheduler` with `die_aware="on"` requires half of
  `intermediate_gateup_size` and half of `hidden_size` to be multiples of the
  MMA tile. The source accepts every multiple of the cluster feature tile, and
  an odd multiple with a `(2, 1)` cluster splits a two-CTA MMA pair across the
  dies.
- `_MetadataPushRouter` and `_DedupMetadataPushRouter` use no interleave when
  `pool_source_interleave` is unset and the interleave tables exceed the
  router's shared-memory limit. Both Standard kernels pass an unset value on
  and take the router's result. The source raises `ValueError` for such a
  layer, for example 32 ranks with 1,664 experts.
- The descriptors of both routers, `TokenCommNonDeterministic` and both
  Standard kernels accept `pool_source_interleave=None` as unset. The
  source's descriptor check rejects `None`.
- `gate_release_threshold` in `token_comm.py` rounds the release threshold
  of the delayed combine warps up. The source rounds down, so 1% of 32
  dispatch warps waits for none.
- `check_gated_combine_warps` in `token_comm.py` refuses
  `combine_gated_warps` equal to the combine warps of one CTA when the local
  FC2 output is in the ring. The source accepts it. Only the combine warps
  retire a token block of the ring, so dispatch and the delayed warps would
  wait for each other.
- The adaptive route's range check in `token_comm.py` also requires a zero
  high word of a 64-bit expert id. The source checks the low word only.
- `DeviceWorkspace.element_ptr` multiplies the index by the region's stride.
  The source assumes unit stride.
- `check_token_operand_width` refuses a static column stride other than 1.
- `TopkReduce.__call__` refuses `ready_target` without `ready_flags`, and
  `shared_term` on a reduce built with `rms_norm=True`.
- The Blackwell Standard MegaMoE kernel passes its `shared_expert` flag to
  `refuse_unsupported_narrow_tokens`. The source passes `False`.
- `GenphaseTokenComm._complete_dropped_pick` fills the cell of a dropped pick
  with zero bits when the combine plane is not bit-inverted. The source
  writes all ones for both encodings.
- `pre_unification/comm/token_comm.py` widens a token row to 64 bits before
  the multiplication by the row's byte width, in the two pull paths and the
  push path. The source multiplies in 32 bits, so a BF16 row of hidden 8192
  gives a negative offset from row 131,072.

`tests/moe_ep/test_megamoe_topk_reduce_operands.py` covers the reducer
changes on SM100, SM103 and SM107.
`tests/cpu/moe_ep/test_megamoe_kernel_option_checks.py` covers the interleave
default, the release threshold, the delayed combine warps with a ring, the
column stride check and the 64-bit row offsets.

FlashInfer routes batch-invariant MegaMoE through cuDNN's `MoeEp` API.
When refreshing this export, omit the provider's separate arithmetic path
from both `pre_unification/` and `sources/`. This includes its descriptor
fields, activation and quantization helpers, fixed instruction shapes, top-k
reducers, and compiled-name suffixes. Keep the ordinary kernels' dynamic
instruction shapes, shared routing masks and reduction options. The manifest
records the resulting files after this in-tree change. Refresh both reducer
hashes in `benchmarks/bench_cake_megamoe_topk_reduce.py` when their files change.

### Shared Blackwell and Hopper helpers

Both provider snapshots omit the standalone Blackwell NVFP4 implementation.
After applying the provider updates, remove `dynamic_mainloop.py`, `kernel_fc12.py`,
`mega_runner.py`, `runner_fc12.py`, `runner_fc12_common.py` and
`simulate_fc1_fc2_sched.py` from `pre_unification/moe_nvfp4_swapab/` if the
exporter pulls them in transitively. The manifest explicitly selects the
communication, reference and timing helpers formerly brought in by the runner.

Preserve the following shared definitions in that directory on refresh.

- `megamoe_kernel.py` contains workspace layout helpers and constants used by
  Blackwell BF16, Hopper and the experimental Nemotron adapter.
- `epilogue.py` supplies `_TmemTranspose16x32Core._tmem_layout` and
  `_red_add_relaxed_sys_v2_bf16x2`. Keep the imports from this module in
  `moe_bf16_glu/epilogue_base.py` limited to these two helpers.
- `mega_reference.py` supplies `_to_cute_tensor` for the BF16 reference and
  `combine_roundtrip_to_fp32` for the reference adapters.
- Keep the transpose helpers, BF16/MXFP8 FC2 epilogue and combine quantizers
  in `epilogue_refactor.py`. Omit the standalone NVFP4 FC1 epilogue, its
  FP32 activation quantizer and the fused NVFP4 entry point. Hopper and
  Blackwell also use the scheduling and top-k reduction helpers here.

The experimental Nemotron MXFP8 kernel owns its MMA geometry, shared-memory
budget and scale-factor copy helpers. It no longer inherits an NVFP4 kernel.

Verify every Python file against the manifest and reject missing or extra
files. The exporter, provider patches and release patch are maintained with
the source export records and are not included in this package. Make kernel
changes there, regenerate the export and run the affected adapter, numerical
and graph tests. Do not edit or format generated kernel files separately.

The two implementation trees retain their own helpers. FlashInfer's Blackwell
and Rubin staging adapters also use `pre_unification/comm/inputs_process.py`.
That is a direct adapter dependency; the provider's `sources/` kernels do not
import the other implementation tree. All imports are package-qualified, so
the exported architectures can coexist without global `common` or `src` aliases.

## Retained integration changes

Blackwell standard and GenPhase preserve FlashInfer's supported quantization
formats, N64 GenPhase geometries and compiled identities.
Routing guards, invalid-route reduction, per-token activation scales,
deferred outputs and persistent finalization remain part of the export.
FC1 writes padded scale columns before FC2 can read them from temporary storage.
The temporary buffer remains caller-owned and is retained across graph replay.

Rubin retains the integration changes from [FlashInfer #9426](https://github.com/flashinfer-ai/flashinfer/pull/9426):
READY publication after bulk-store completion, scale-padding initialization,
shared-expert fusion, deduplicated combine, GenPhase inbox lifetime and rollover
handling. Both variants keep their supported
communication settings and separate compiled identities.

Rubin inference can use ready-tagged route records for fused dispatch within
one NVLink domain. With this exchange, each activation pull waits on its own
record, and each rank publishes its per-expert route counts as `count + 1`,
so a zero word reads as not yet arrived. Every reader of those words
subtracts 1: the helper CTA, the route total of the push CTA and its source
interleave. Staged dispatch, dedicated communication CTAs, and deduplicated
epilogue-tail combine use the fenced protocol.
Apply the route-exchange patch from the source export records and check the
four updated file hashes when refreshing the package.

The reference-op helper kernels in
`pre_unification/moe_nvfp4_swapab/cute_ref_ops.py` launch on the caller's current
CUDA stream, passed as a launch argument. Preserve this across future snapshot
refreshes.

Hopper retains FlashInfer's hybrid FP4 path, grouped and deduplicated return,
batched and rotated pulls, segmented readiness and SM90 reduction routines.
Its FC2 activation (h) scale block is configurable, 64 or 128 channels. FP8
blockwise uses 128, which the FlashInfer FP8 adapter requests explicitly. The
hybrid FP4 kernels default to 64; the FlashInfer NVFP4 / MXFP4 / INT4 adapters
choose per shape (`fc2_act_scale_k`: 128 for 384 experts / top-6, else 64).
Input and weight scale blocks remain 128. The scale choice also selects the
matching reference and heuristic table.

The hybrid FP4 stage-release fences in
`pre_unification/moe_hopper_fp8/kernel_mxfp4_fp8_glu_fc12_swapab.py` are an
in-tree change made after the export (manifest hash updated); preserve them
across future snapshot refreshes.

The hybrid FP4 FC2 row-store changes in
`pre_unification/moe_hopper_fp8/{epilogue_fp8_swapab,kernel_mxfp4_fp8_glu_fc12_swapab,megamoe_kernel_fp8}.py`
are further in-tree changes made after the export (manifest hashes updated);
preserve them across future snapshot refreshes.

The hybrid FP4 decode forms, single-barrier tail, split reduce tail and the
split route scatter of rank dedup (`parallel_route_scatter`) in
`pre_unification/comm/token_comm.py`,
`pre_unification/moe_nvfp4_swapab/fc1_fc2_fuse_sched.py` and
`pre_unification/moe_hopper_fp8/{epilogue_fp8_swapab,kernel_fp8_glu_fc12_swapab,kernel_mxfp4_fp8_glu_fc12_swapab,megamoe_kernel_fp8,mxfp4_policy,mxfp4_reduce_tail}.py`
are an in-tree change made after the export (manifest hashes updated, one file
added); preserve them across future snapshot refreshes. The added file is
`mxfp4_reduce_tail.py`: only the SM90 MXFP4 adapter imports it and the
manifest's module selection does not name it, so the export does not produce
it. On a refresh, copy it into the staged tree with the other in-tree changes
before verifying against the manifest.

BF16xMXFP8 transform and MMA issue (2026-11-09):
`kernel_mxfp8_bf16_glu_fc12.py` adds `direct_bf16_cvt` (direct E4M3x2->BF16x2
convert in the transform warps), `runtime_mma_split` (N128 only: one N64
instruction for tiles of at most 64 valid tokens, one N128 instruction above
that) and the `((256, 64, 128), "tmem", False, 128)` implementation tuple.
`epilogue_mxfp8_bf16.py` stores FC1 hand-off rows in the N128 block-swapped
order, which FC2's N128 instruction undoes. `num_weight_stages` decouples the
raw weight/scale SMEM stages from the transformed stages, and
`megamoe_kernel_mxfp8_bf16.py` forwards the arguments. All are bit-identical to
the previous kernel. Upstream candidate.

BF16xMXFP8 B-stage count (2026-11-09):
`kernel_mxfp8_bf16_glu_fc12.py` raises the default `"b"` pipeline depth from 2
to 4 (3 for the N256/`smem` implementation, whose 4-stage launch exceeds the
SM100 shared-memory limit) and adds an optional `num_activation_stages`
constructor argument (2 up to that per-implementation maximum) that overrides
it. `megamoe_kernel_mxfp8_bf16.py` also forwards the argument (not in the MR) so
`MegaMoEBf16Mxfp8Config` can expose it as `num_activation_stages` (default
`None`: per-implementation depth, clamped to the SMEM left after the MegaMoE
dispatch buffer). Drop once the MR merges and the tree re-syncs past it.

## FlashInfer selectors

SM100's unsuffixed `sm100_nvfp4_nvfp4_bf16_cutedsl` and
`sm100_mxfp8_mxfp8_bf16_cutedsl` selectors use `sources/`. Set
`kernel_variant="genphase"` for GenPhase. BF16/BF16 and BF16/MXFP8 remain
under `pre_unification/` with their existing selectors. The older MXFP8 runtime
is replaced by the `sources/` implementation.
The retired MXFP8 snapshot remains available at FlashInfer revision
`9e37595004d839e934a5444b4a71d6026034b136` under
`flashinfer/moe_ep/kernel_src/sm100/cutedsl_megamoe/src/moe_mxfp8_glu/`.
It is not included in this export.

The `_next` selectors and deprecated `nvfp4_cutedsl` / `mxfp8_cutedsl` shorthand
names are removed. Compatible tuning records from the former `_next`
implementation retain their namespace and identity through the rename. Tuning
for the retired NVFP4 and MXFP8 implementations is incompatible with these kernels.
Use the replacement's native controls; unsupported legacy scheduler controls
are rejected rather than silently ignored.

SM90 and SM107 selectors keep their existing names. SM120's separately
maintained split and swap-AB drops live under `kernels/flashinfer/` with their
own vendoring records. The backend and adapter checks determine supported SM
capabilities; a source directory name does not admit another device.

## Tuning and qualification

Tuning controls and measurements remain specific to each adapter:
[SM90](../../shims/sm90/cutedsl_megamoe/TUNING.md),
[SM100](../../shims/sm100/cutedsl_megamoe/TUNING.md), and
[SM107](../../shims/sm107/cutedsl_megamoe/TUNING.md).
Source provenance does not imply GPU qualification on every supported device.
Retain each measurement's source revision, workload and timing boundary when
refreshing these records.

## Clamped squared ReLU

`activation='clamped_relu2'` selects `(16*tanh(relu(x)/16))**2` with hardware
tanh and nongated FC1 weights. It supports MXFP8 E4M3 GenPhase with BF16 combine,
one epilogue warpgroup, an intermediate width divisible by 128, and
`die_aware="off"`. Shared experts and dedup are not supported
for this activation.

Canonical FC1 weights have shape `[E, I, H]`, without gate/up interleaving;
FC2 remains `[E, H, I]`. Prequantized weights retain their payload bytes.
Low-level preprocessing helpers require `gated=False`.

On a vendor refresh, after release preparation, reapply the Rubin activation
changes from [FlashInfer #9729](https://github.com/flashinfer-ai/flashinfer/pull/9729)
to `sources/kernel_src/rubin/inference/mega/`:

- `block_scaled_swap_ab_fc12_epilogue.py`: preserve the nongated FC1 layout,
  hardware-tanh activation, and E4M3 in-thread quantization guard.
- `block_scaled_swap_ab_fc12_mainloop_gen_specialized.py`: preserve the
  activation-dependent FC1 staging and shared-memory budget.
- `block_scaled_swap_ab_mega_moe_kernel.py`: retain the unsupported-activation
  guard for the standard variant.
- `block_scaled_swap_ab_mega_moe_kernel_gen_specialized.py`: preserve activation
  validation, nongated intermediate geometry, and distinct compiled identity.

Update these files' SHA-256 entries in `export_manifest.json` after reapplying
the changes; it records the final vendored bytes. Run
`tests/moe_ep/test_provider_package.py` and the affected SM107 activation and
EP4 graph-replay tests before accepting the refresh.

Blackwell Standard uses the retained GenPhase shared-expert components to
run an optional MXFP8 FFN. These are FlashInfer changes to the provider
snapshot, so a refresh overwrites them. On refresh, retain the shared FC1
readiness, tile loads, and final reduction in the Standard
`block_scaled_swap_ab_fc12_extension.py`,
`block_scaled_swap_ab_fc12_mainloop.py`, and
`block_scaled_swap_ab_mega_moe_kernel.py` files under
`sources/kernel_src/blackwell/inference/mega/`. FC2 loads whole four-block
scale-factor atoms of the FC1 output. The source initializes that padding
itself: the Blackwell and Rubin FC1 epilogues call `store_fc1_scale_factor`
from `sources/helpers/dsl_helpers.py` when `fc1_sf_needs_padding` reports that
the intermediate size is not a multiple of four blocks, so no FlashInfer
change is retained for it.

The shared Standard build also runs at N256, where SM100 keeps two accumulator
stages that overlap by the scale-factor columns, and under preferred and
fallback clusters. Retain `supports_overlapping_accumulator` in the same
epilogue file with the subtile order, early accumulator release and preloaded
transpose workspace it selects in the FC1 and FC2 tile loops; the merge of
the routed and shared overlapping TMEM plans and `shared_target_epilogue_class`
in `sources/kernel_src/blackwell/inference/genphase/shared_expert_helper.py`;
and the preferred and fallback shared token atoms in the Standard mainloop's
`run_tma_b`. Epilogues that leave the flag off, GenPhase included, compile the
previous loops.

The shared Standard and GenPhase kernels also take the live row count as the
trailing `shared_execution_rows` launch scalar and limit the shared FC1 and
FC2 tiles to those rows. Retain `takes_shared_execution_rows`,
`_clamp_shared_execution_rows` and `_bind_shared_execution_rows` in
`shared_expert_helper.py`, and in both kernel files the scalar in `__call__`
(after `tmp_buffer` in the split GenPhase entry), `_launch`, `_kernel` and the
AOT fake arguments and defaults. The same
scalar limits the separate top-k reduce through `_bound_reduce_rows`, with
`_wait_for_fc12_tail` launched in its place when no row is staged. Verify both the shared and routed-only kernels
before updating their manifest hashes.
