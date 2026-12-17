# Benchmark the experimental PrimsTS TopK wrappers

Run from the FlashInfer repository root with a matching development
installation, CUDA, CuTe DSL and CUPTI Python bindings. GPU examples need
a supported Blackwell GPU. See the [tuning guide](../SKILL.md) for wrapper
inputs and `ThrowawayTopKSpec`. Start with the public benchmark, not a
single stage: selection and exact recovery can change the result of a
performance comparison.

## Examples

### Run one shape

Use `--keys` for **compressed keys** or `--kv` for **original tokens**,
not both. `--q` counts queries per request. Match the serving compression
ratio, batch, head count, weights and TopK. These examples compare the
public selective path with a dense scorer followed by TopK. For a quick
look, print one run order: Full + GVRv2 (A), then PrimsTS (B).

```bash
python benchmarks/bench_mqa_topk.py --phase prefill --backend primsts \
  --num-heads 8 --batch-size 1 --q 256 --keys 8192 --top-k 512 \
  --compression-ratio 4 --autotune --exact-oracle \
  --construction-order a-first --timing-protocol natural

python benchmarks/bench_mqa_topk.py --phase decode --backend primsts \
  --num-heads 8 --batch-size 8 --q 1 --keys 8192 --top-k 512 \
  --compression-ratio 4 --autotune \
  --construction-order a-first --timing-protocol natural
```

The report starts with `Natural order; fixed timer, one block per arm.`
It shows absolute times in microseconds and the ratio of baseline time
to candidate time. For qualification, use `--timing-protocol block` to
measure baseline variation and check for order effects. Summarize only
the baseline-first measurements. To check initialization separately, use
`--construction-order b-first` in a fresh process. This changes which
route is built first, not the timing protocol.
For decode revision comparisons the benchmark also accepts
`--a-tree` and `--b-tree` pointing at two local checkouts. Use separate
JIT and autotune caches, and let each revision tune itself.

### Compare the default and tuned chains

Use `--compare-top` to time the first legal tactic (`Top`) and then the
autotuned winner (`Tuned`) on the same inputs. Without this flag, an
autotuned chain run measures only `Tuned`. Both include recovery.

```bash
python -m flashinfer.experimental.attn_scores.prims_ts.tools.bench_prims_ts_attn_score \
  --preset prefill --kernel chain --num-heads 8 --query-rows 256 \
  --kv-len 8192 --top-k 512 --autotune --autotune-l2 hot --compare-top
```

Here `--kv-len` counts compressed keys. The stage tool's `--autotune-l2`
sets the **ranking** policy, not the timer after selection. Use `hot` for
prefill and `cold` for decode. The following check compares the default
decode chain with a dense reference without timing it. Before replay, the
tool fills candidate buffers with invalid values to expose stale results:

```bash
python -m flashinfer.experimental.attn_scores.prims_ts.tools.bench_prims_ts_attn_score \
  --preset decode --kernel chain --num-heads 8 --kv-len 8192 \
  --no-autotune --correctness-only
```

### Isolate a stage

Preview candidate scorer (K2) configurations on CPU before compiling.
`Dispatch` is the baseline. Comma-separated values create alternatives
in command-line order. Check the resolved fields and skipped combinations:
two requests can resolve to the same kernel.

```bash
CUDA_VISIBLE_DEVICES='' python -m flashinfer.experimental.attn_scores.prims_ts.tools.bench_prims_ts_attn_score \
  --preset decode --kernel candidate --num-heads 8 --kv-len 8192 \
  --config k2.interleave_mma_scales=true,false --autotune-l2 cold --list-config
```

Remove `CUDA_VISIBLE_DEVICES=''` and `--list-config` to run the sweep on
a GPU. For the sampler (K1), measure through threshold publication. In
decode this includes metadata and schedule preparation, so the result is
not a later-layer time.

```bash
python -m flashinfer.experimental.attn_scores.prims_ts.tools.bench_prims_ts_attn_score \
  --preset decode --kernel sample --num-heads 8 --kv-len 8192 \
  --autotune-l2 cold --activities required
```

Use `--config k1.FIELD=VALUE` for sampler changes. Add `--list-config`
to preview a stage or chain command on CPU. A preview cannot predict the
device's autotuned winner. Overlapping stage durations do not add up to
layer latency; confirm any gain with the public wrapper.

### Try a shortlist change

First check that a new tactic is valid for the target group of workloads
(the band). This CPU dry run prints the first variant (`--cell-arm A`) without
changing the [packaged table](../prims_ts_attn_score_configs.json):

```bash
table=flashinfer/experimental/attn_scores/prims_ts/prims_ts_attn_score_configs.json
work=$(mktemp -d)
CUDA_VISIBLE_DEVICES='' python -m flashinfer.experimental.attn_scores.prims_ts.tools.bench_prims_ts_attn_score \
  --preset prefill --num-heads 8 --kv-len 8192 --config k2.skip_popc=true \
  --preview-shape-cells "$table" --output "$work/preview.json"
CUDA_VISIBLE_DEVICES='' python -m flashinfer.experimental.attn_scores.prims_ts.tools.tune_prims_ts_attn_score \
  write-concrete-cells --cell-table "$table" --cell-result "$work/preview.json" \
  --cell-arm A --dry-run
```

A preview is not evidence of a speedup. For a measured draft, remove
`CUDA_VISIBLE_DEVICES=''` from the benchmark command, replace
`--preview-shape-cells` with `--explore-shape-cells` and add
`--autotune --timing-protocol block`. Use a fresh output file and pass it
as `--cell-result` to `write-concrete-cells`. Replace `--dry-run` with
`--work-dir "$work"` to write the draft if the tactic qualifies.
The exporter checks the input table digest and applies its own timing and
A/A limits before writing `SHORTLISTS.json`. Review the draft rather than
replacing the packaged table with a single sweep result.

For a band sweep, `--tune-plan` takes a JSON object with a `cells` array
of exact workloads. See `normalize_workload` and `run_tune_plan` in the
[benchmark](bench_prims_ts_attn_score.py) for the fields and defaults.
Give `seed` the draft `--cell-table`, the plan and a separate `--out`
probe table. This gives workloads that borrow a neighboring band's tactics
their own entries. Benchmark the same `--tune-plan` with `--kernel chain`,
`--autotune`, `--probe-table` and a fresh `--output` directory. Run `rank` with the
same plan, the probe as `--cell-table`, that directory as `--work-dir`
and the same `--autotune-l2` policy. Point `--out` at a copy of the full
table so unmeasured bands survive. [Qualify the resulting shortlist](../SKILL.md#add-a-tactic-to-the-shortlist)
through the public wrappers.

After a table or kernel change, resolve the representative compile
fixtures on CPU. Add `--aot-build-jobs` with a worker count to compile
them as well. Resolving fixtures alone does not test execution.

```bash
work=$(mktemp -d)
CUDA_VISIBLE_DEVICES='' python -m flashinfer.experimental.attn_scores.prims_ts.tools.tune_prims_ts_attn_score \
  aot --gpu-arch sm_103a --aot-specs "$work/fixtures.json"
```

## Interpret the measurements

1. Warm up the exact shapes outside graph capture. Report compilation,
   autotune profiling and steady-state latency separately. Keep clocks,
   device, data and allocation conditions matched. Record the GPU model
   and both absolute latencies, not just a ratio.
2. Report per-step setup separately from per-layer execution. Prefill
   tuning ranks sampling, scoring and selection with a warm GPU cache.
   Synthetic rows cannot predict recovery. Time the complete warm serving
   call on live inputs, including any recovery and requested output work.
3. Decode tuning includes recovery but amortizes first-layer publication.
   To reproduce this objective, prime each wrapper with its own first
   call. Before **each** later-layer replay, read a buffer three times
   the size of the GPU's L2 cache and wait for the read to finish. Keep
   this flush outside the CUPTI span from first kernel start to last kernel end.
   A back-to-back replay block is not a cold measurement. Do not label
   the benchmark's default block time as cold just because tuning was cold.
4. Run the baseline twice (A/A). Record the spread without discarding runs.
   Accumulate at least 100 ms of device time per block, not wall time.
   Report only the baseline-first order: give the two median latencies and
   percent time saved, `100 * (1 - candidate / baseline)`. Reverse the order to
   check sensitivity. Flag a regression only if the candidate takes over
   1% longer in both orders.
5. Check every row against exact dense FP32 TopK before trusting timing.
   Recall is the number of matching keys divided by the smaller of TopK
   and the visible length. Credit equal-score cutoff swaps, not duplicates
   or out-of-range keys. For an empty row require only `-1`. Repeat after
   changing the live lengths and replaying the graph.

## Modules

| Module | Purpose |
| --- | --- |
| [bench_mqa_topk.py](../../../../../benchmarks/bench_mqa_topk.py) | Compare public wrappers with Full + GVRv2. Decode also supports tactic overrides and comparisons between checkouts. |
| [bench_prims_ts_attn_score.py](bench_prims_ts_attn_score.py) | Preview and measure the candidate scorer (`candidate`, the default), sampler (`sample`) or public wrapper (`chain`). |
| [tune_prims_ts_attn_score.py](tune_prims_ts_attn_score.py) | Summarize stage sweeps, append tactics, seed and rank bands, format tables and generate compile fixtures. |
| [decode_benchmark_inputs.py](decode_benchmark_inputs.py) | Build paged inputs and decode routes, check the results and run each comparison. |
| [benchmark_utils.py](benchmark_utils.py) | Share timers, correctness checks, prefill controls and report formatting. |
| [aot_fixtures.py](aot_fixtures.py) | Compile representative launches on CPU without a GPU. |

See the [benchmark reference](../../../../../benchmarks/README_mqa_topk.md)
for input generation and output formats. Each CLI accepts `--help`.

## Decode METADATA tactics

Decode needs request bounds and a work schedule. Preview the candidate
scorer (K2) with separate metadata preparation instead of inline preparation:

```bash
CUDA_VISIBLE_DEVICES='' python -m flashinfer.experimental.attn_scores.prims_ts.tools.bench_prims_ts_attn_score \
  --preset decode --kernel candidate --num-heads 8 --kv-len 8192 \
  --config k2.inline_balanced=false --autotune-l2 cold --list-config
```

In the shortlist, store `"inline_meta": false` **beside** `k2_candidate`,
not `inline_balanced` inside it. Omit `inline_meta` for the default layout.
The binder resolves K2 geometry first, then applies the metadata choice
and checks that it fits. Generated K1 and K2 pairings keep this choice
with K2. Compare first and later layers separately: the first publishes
the schedule, while later layers reuse it.
