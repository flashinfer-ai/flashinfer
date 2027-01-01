---
name: primsts-indexer-optimization
description: Develop and tune PrimsTS FP8 throwaway TopK kernels and qualify shortlist tactics through the public FlashInfer prefill and paged decode wrappers.
---

# Tune the PrimsTS TopK indexer

Use the same wrapper, input distribution and call sequence as the application.
The indexer scores keys and returns indices, not a materialized logits matrix.
It discards most scores after selection. Sampling changes the work needed to
find the winners, not which keys qualify.

See [tools/README.md](tools/README.md) for benchmark, preview, tuning and
shortlist export commands. Start with the [feedback loop](#rapid-feedback-loop).

## Choose the public path

Import the wrappers and `ThrowawayTopKSpec` from `flashinfer`. PrimsTS is
experimental and JIT compiled. Use a supported Blackwell device and request
`backend="primsts"` explicitly. Check `resolved_backend` before comparing
results: continuous prefill defaults to `cutedsl`, and `auto` is not a way
to request PrimsTS. Paged decode supports only `primsts`.

- **Continuous prefill:** construct `FP8MQATopKWrapper` with the maximum
  context, chunk and batch sizes. Call `plan(qo_indptr, kv_indptr)` with
  original-token prefixes, then `run(q, weights, k, k_scale=scales)` for
  each layer. For a partially filled chunk, pass `num_query_rows` to `plan`.
- **Paged decode:** construct `FP8PagedMQATopKWrapper` with the page size
  and room for all query rows in a step. Call
  `plan(seq_lens, block_table, next_n=next_n)` once per step with compressed
  lengths, then `run(q, weights, kv_fused)` per layer. The pool stores FP8
  keys followed by their FP32 scales within each page. Returned indices
  are logical keys within each request, not physical page offsets.

Preserve the compression ratio, live lengths, page mapping, FP8 values,
key scales and head weights. Random weights and a shared multiplier exercise
different arithmetic. For a common weight, set `uniform_query_weight=True`
and pass a finite Python scalar; omitting it means one. A captured graph
keeps its scalar. Recapture to change it.

## Tune before capture

Start with `spec=None`. If memory or latency calls for a different tradeoff,
pass `spec=ThrowawayTopKSpec(...)` at construction and change one field at
a time. Unset fields keep their adaptive defaults.

| Field | Tradeoff |
| --- | --- |
| `max_samples` | More draws can improve the threshold estimate but cost time and space. |
| `sample_rank_sigma` | A larger margin admits more candidates; fewer rows may underfill, but more may overflow. |
| `max_candidates` | More storage per prefill row reduces overflow risk. Paged decode rejects this override. |
| `max_num_banks` | Limits independent writers and can exclude schedules; it does not resize their storage. |

Run representative calls inside `with flashinfer.autotune(True):` before
capturing a graph. Let each build tune independently. Reusing the other
build's winner measures a forced configuration, not the user experience.

- Prefill ranks warm graph calls through sampling (K1), candidate scoring
  (K2) and selection (K3). The inputs are still warm in the GPU's L2 cache.
  Synthetic inputs cannot predict which live rows need recovery (K4), so
  recovery and optional sorting stay outside this ranking.
- Decode ranks a cold later layer, including recovery. Each candidate first
  publishes its own bounds and schedule in an untimed call. Later layers
  reuse those bounds but read different pages, with other model work
  between calls. Including publication would overcharge every layer.

## Qualify the result

Measure the complete serving call, including recovery. The fastest trial
can lose on real data. Follow the [benchmark recipes](tools/README.md)
for input units, cache controls and timing boundaries. Use the same GPU
and inputs for the baseline and candidate. Accumulate at least 100 ms of
device time per block and [check for order effects](#tune-and-iterate).

For each row, form the dense FP32 reference over visible keys only. Apply
ReLU to each head's dot product, multiply by its head weight, sum across
heads and apply the key scale. Compare distinct valid IDs with exact TopK
as a set. Accept swaps only at a tied cutoff. Require full recall and `-1`
padding where fewer than `top_k` keys are visible. Set `return_topk_scores=True`
on the wrapper to check scores at the selected IDs: a wrong positive
multiplier can preserve every ID.

Check eager execution and graph replay. Keep the wrapper and bound buffers
alive, change lengths in place, and replay a short or empty step between
populated steps. This exposes stale results that repeating one input hides.

## Rapid feedback loop

One shape, one change. Run the [bench_prims_ts_attn_score.py](tools/README.md#compare-the-default-and-tuned-chains)
example for your shape with `--kernel chain --autotune --activities required --output run.json`.
Check the metrics, decide what to keep and repeat. Try more shapes only
after the correct public call wins consistently.

No single command prints everything. Use the same tool for `--kernel`
probes and [bench_mqa_topk.py](tools/README.md#run-one-shape) `--autotune`
for wrapper comparisons. Match inputs, check the tactic and use fresh `--output` paths.

**Measure only with the shipped tools.** Time the sampler (K1) and the
candidate scorer (K2) with
[bench_prims_ts_attn_score.py](tools/bench_prims_ts_attn_score.py). Time
the full chain and recovery (K4) with
[bench_mqa_topk.py](../../../../benchmarks/bench_mqa_topk.py). Generate
shortlists only with
[tune_prims_ts_attn_score.py](tools/tune_prims_ts_attn_score.py). Do not
write a private timing or tuning script. A one-off harness drifts from
the production call path, and its numbers cannot be reproduced or
reviewed. If a tool cannot express a measurement, or its result disagrees
with the public wrapper, fix the tool in the same change. Keep it readable
and operable by people as well as agents. Every new optimization or
feature must be reachable from the benchmark through a flag or a
`--config k1.`/`k2.` field that `--list-config` shows, with a matching row
in the [contract tests](#configuration-field-groups). Report the exact
command line with each number.

| Metric | How to get it | What it tells you | When it moves |
| --- | --- | --- | --- |
| Exact TopK recall | [Wrapper](tools/README.md#run-one-shape) `--phase prefill --exact-oracle`: `rows[].correctness.topk_recall.selective`. Decode chain: `correctness.after.Tuned.ok` (pass/fail only). | Did every key meet the cutoff? | Stop on misses. Check [ties and bounds](#qualify-the-result). |
| Underfilled, overflowed and K4 recovery rows | [Sampler](tools/README.md#isolate-a-stage) `--kernel sample`: count `underflow_rows`, `overflow_rows`, `recovery_rows` in `correctness.after.Dispatch.admission` (`before` on early failure). | Repairs can span whole prefill tiles. | Check thresholds for underfill, segment limits for overflow. |
| Warm prefill latency | [Chain](tools/README.md#compare-the-default-and-tuned-chains) `--preset prefill --autotune-l2 hot`: `comparison.blocks.Tuned.median_us`. | Full call including recovery. | If K2 improves alone, check K3 and K4. |
| Cold later-layer decode latency | [Wrapper](tools/README.md#interpret-the-measurements) `--phase decode --timing-scope layer` reuses bounds but does not flush L2. Evict before each replay outside the first-to-last kernel CUPTI span. | Cost with cold pages. | Verify eviction. The chain's `--autotune-l2 cold` only changes ranking. |
| K1/K2/K3/K4 exclusive time and overlap | [Chain](tools/README.md#compare-the-default-and-tuned-chains) `--activities required`: `activities.Tuned.summary.stages[].median_exclusive_us`. Intersect stage intervals in `activities.Tuned.replays[].nodes` for overlap. | Where time moved; overlap includes waits. | Investigate growing exclusive time, not summed medians. |
| K2 admissions per row | [Scorer](tools/README.md#isolate-a-stage) `--kernel candidate`: per-row `producer_count` and `stored_count` under `correctness.after`. | Demand vs records kept at fixed thresholds. | If counts diverge, locate overflow. |
| Peak segment use vs capacity | [Scorer](tools/README.md#isolate-a-stage) `--kernel candidate`: no exported peak. Inspect `raw` vs `limits` in [CandidateOracle.check](tools/bench_prims_ts_attn_score.py), or `sizes` vs `span` in `_check_banked_records` for banked decode. | Local pressure hidden by row totals. | Rebalance work at the fullest segment. |
| Selected tactic and trial count | [Chain](tools/README.md#compare-the-default-and-tuned-chains) `--autotune`: `arms.Tuned.tactic`; count `arms.Tuned.autotune_profiling.profiles`. | Changed pick or search size. | Compare resolved tactics and trial times. |
| Autotune seconds excluding JIT | [Chain](tools/README.md#try-a-shortlist-change) `--autotune`: `arms.Tuned.autotune_profiling.profiling_seconds`. | Per-shape cost vs previous merge base. | [Narrow or remove](#autotune-time-limit) costly tactics and retest. |
| A/A drift | [Wrapper](tools/README.md#run-one-shape) `--timing-protocol block`: `rows[].comparison.aa_floor_pct`. | Repeat spread, not a gate. | Repeat close calls. Report [baseline first only](#tune-and-iterate). |

## Develop a kernel change

Trace the [tasks](attn_score_tasks.py) and their [kernel](attn_score_kernel.py)
in this checkout. Which warp produces each resource, which warps consume
it, and when can the producer reuse it?

**Make a testable prediction.** Start from the plan the autotuner selected.
For example, if uneven work leaves some thread blocks idle, redistributing
it should shorten the longest assignment and reduce scorer time. Change one
mechanism, wherever the evidence points; the existing configuration
settings need not bound the exploration, though a kept change must end up
in a setting (see [field groups](#configuration-field-groups)).
[Preview the tactic](tools/README.md#examples), then check the
actual launch, tile sizes and work per item. An override can resolve to
the original plan or silently change more than the field under test.

**Check the scorer before the selector.** Hold admission thresholds fixed
when comparing candidate scorers (K2). In a public run, check each scorer
against its own sampler's (K1) thresholds. A new sampler can change the
candidate count without changing TopK. Check row bounds, counts and which
segment owns each record. For a scheduling change, compare live records
by row and key, including score bits, not by arrival order.

Fill scratch space and outputs with invalid values before graph replay so
stale records stand out. Exercise overflow and recovery (K4), then check
the final selection against the dense reference above. Keep these probes
local. Extend a public regression test only for a failure it would otherwise
miss, such as stale results after an empty step. Test returned values or
documented errors, not a particular tactic, launch shape or cache entry.

## Tune and iterate

[Compare the default and tuned chains](tools/README.md#compare-the-default-and-tuned-chains)
on the same inputs to measure how autotuning affects end-to-end latency.

**Match the timing boundary.** Warm both builds in the same session. Keep
inputs, device and cache policy fixed. Include required resets when timing
the scorer alone. Time the full wrapper separately: sampling, scoring and
selection can overlap, so adding stage times does not give layer latency.
Keep compilation, tuning and diagnostic profiling outside timed blocks.

Run the baseline twice (A/A) and record the spread without rejecting runs.
Time the baseline first, then the candidate. Report only that order: give
both median latencies and the percentage of time saved. Reverse the order
as a sensitivity check. If the gain changes sign or is comparable to the
A/A spread, repeat before attributing it to the change.

**Explain the result before iterating.** Use the [metrics](#rapid-feedback-loop)
to test your prediction. Confirm the gain without the profiler.

## Add a tactic to the shortlist

A shortlist ranks tactics for a group of workloads called a [band](#band-keys).
Use the [shortlist commands](tools/README.md#try-a-shortlist-change) to
[export a draft](#export-and-review-a-change). Append only where the
tactic wins. Change the untuned default only for broad gains.

### Autotune time limit

> **Warning:** Each new shortlist tactic adds autotune time for every
> shape in its bands that can run it, even when it never wins.
> **Per-shape autotune time, excluding JIT compilation, must not increase
> relative to the previous merge base.** Faster serving does not offset
> slower tuning.

Run the same [chain sweep](tools/README.md#try-a-shortlist-change) on
the previous merge base and the proposed revision. Cover each affected
band and its borrowers. Precompile each revision's tactics, keep the
device and ranking policy fixed and start each measurement without a
cached winner. Check that the expected tactics were actually profiled.

Compare `arms.Tuned.autotune_profiling.profiling_seconds` in matching
`cell-*.json` files. This is wall time spent profiling tactics, excluding
preparation, not the winning kernel's runtime. In the
[tuning tool](tools/tune_prims_ts_attn_score.py), use `report-autotune-time`
with `--work-dir` set to each run's output directory. Compare the two
`AUTOTUNE_TIME.json` reports by workload. Report both times and the number
of tactics profiled **for each shape**. An average or a passing absolute
time limit can hide a regression. Remove or narrow tactics that only add
cost and remeasure the final list.

### Qualify the shortlist

**Compare best against best.** Let each revision [tune independently](#tune-before-capture).
Check which tactics were eligible, tried and selected, then time the full
serving call. A forced tactic can explain a gain but cannot show that
callers will see it.

Check both sides of each boundary, including [bands that borrow the list](#how-bands-borrow-tactics).
Test graph replay and the fallback with tuning disabled. Keep a tactic
only where the gain repeats without regressions in the affected shapes.

**Verify the exact revisions.** Match the imported sources to both full
commit SHAs and check the shortlist and loaded binary digests. Names can
survive a rebase or a stale cache hit. Repeat affected comparisons if
either revision changes.

## Shortlist format and maintenance

The [packaged JSON](prims_ts_attn_score_configs.json) has two parts:
`templates` names reusable stage settings and `shortlists` contains one
entry per stored band. Each entry pairs a unique `key` with a nonempty,
ordered `tactics` array. The table describes what to try, not a cached
winner for each shape.

### Band keys

Use `serving_key` in the [band lookup](attn_score_shortlists.py) rather
than inferring the band from a benchmark name. It groups compatible calls
while leaving the exact launch to the planner.

| Key fields | How to match them and why |
| --- | --- |
| `phase`, `arch` | Separate prefill from decode. Related devices share an architecture family, but compile for the actual device. |
| `qkv_dtype`, `logits_dtype`, `num_heads`, `head_dim` | Match the data types and reduction dimensions so the kernel reads the right layout and scores the right number of heads. |
| `math_mode`, `uniform_query_weight` | Preserve the requested arithmetic. Omitted or `false` means explicit weights; `true` uses a common scalar. |
| `next_n` | Decode distinguishes `"1"` from `">1"` query rows per request because they share different amounts of work. Prefill uses `"1"` regardless of chunk length. |
| `max_keys` | Use compressed-key capacity, not the current live length. Take the first inclusive bound: `<=2K`, `<=8K`, `<=32K`, `<=128K`, then `>128K` (`K` = 1024). |
| `max_chunk_size` | Use total query rows, not batch size. The first matching band is `1`, `<=SMs`, `<=2xSMs` or `more`, relative to the device's streaming multiprocessor count. This reflects how much parallel work fits on the GPU. |

For example, two decode requests with one row each share a total row
count with one request of two rows, but their `next_n` bands differ.
Page size and `top_k` are not extra JSON key fields. Check the actual
binding because a shared list does not make every tactic legal.

### Templates and tactic order

Each tactic has a `route` (`auto` or `sampled`) and can override the
sampler (`k1_sample`) and scorer (`k2_candidate`). Leave unspecified
choices to the planner. For [separate decode metadata](tools/README.md#decode-metadata-tactics),
put `"inline_meta": false` beside the stage blocks, not inside K2.

Within a stage, `_template` names a partial block. A template can name
another template. Resolve the chain from the oldest parent to the child,
then apply the stage's own fields last. For example, the packaged block
`{"_template": "sm100f.decode.k1_sample", "proposal": "parallel_histogram"}`
changes the proposal but inherits the sampler implementation and serial
accumulation setting. Missing names and cycles are errors. Prefer a local
override for a local change: editing a parent changes every descendant
that inherits that field.

Tactic zero is the untuned default if legal; otherwise the first legal
tactic serves the call. Append rather than reorder to preserve this path
and the stored indices. For autotuning, `chain_product` keeps stored
tactics first, then adds missing K1 and K2 combinations. The route stays
with K1 and the metadata choice stays with K2. One new sampler can thus
add a trial for each compatible scorer, not just one trial.

### Configuration field groups

Fold a kept optimization into an existing setting of
[AttnScoreConfig](attn_score_config.py) where one fits, so the tuner and
shortlists can select it. When no setting can carry it, add one: put it
in exactly one group, in the order below, and add a row with
`--config k2.<field>=<value>` (or `k1.`) to
`test_bench_explores_the_kernels_the_wrapper_launches` in
[the contract tests](../../../../tests/experimental/attn_scores/test_attn_score_contracts.py),
which checks that the overridden kernel is the one the public wrapper
runs. **Sort field names alphabetically within each group**, not across
groups. This keeps the ownership of each
setting visible in review. Never alphabetize the ranked `tactics` array.

- **ABI (`ABI_FIELDS`):** the caller's data and launch contract, such as
  `math_mode` and `page_size`. A tuned tactic must not change how callers
  or subsequent stages interpret the buffers.
- **Tactic (`TACTIC_FIELDS`):** execution and layout choices such as
  `num_kv_stages` and `tile_q`. Expose only valid overrides through
  [AttnScoreTactic](attn_score_tactics.py) so a trial preserves the ABI.
- **Architecture (`ARCH_FIELDS`):** `smem_capacity` and `tmem_columns`
  come from the target. Tuning cannot increase hardware capacity.

### How bands borrow tactics

For the requested row band, try the requested key capacity and then
larger capacities. Repeat that search for successively larger row bands,
then smaller ones in descending order. At each position try the requested
math mode before `relu_fast`. Only the list is borrowed: the actual
shape and requested math still govern which tactics can run.

For uniform weights, scalar-specific tactics come first. The runtime
also tries generic tactics adapted to the scalar contract, or uses them
alone if there is no scalar list at that position. This avoids duplicating
the whole table. Check borrowers when changing a shared list: a shape
can gain or lose trials even when its own key never appears in the diff.

### Export and review a change

Use the [shortlist recipe](tools/README.md#try-a-shortlist-change) on a
copy of the full table. Keep the original for comparison.

1. If the band borrows a list, use `seed` with a `--tune-plan` to give
   it a separate entry in a probe table. This avoids changing the donor
   by mistake. Preview with `--preview-shape-cells` and check the key and
   resolved fields with `write-concrete-cells --dry-run`.
2. Measure with `--explore-shape-cells`, autotuning and block timing.
   Pass the measured result and the same input table to `write-concrete-cells`.
   It checks the table digest and writes `SHORTLISTS.json` for a qualifying
   tactic. Use `--promote` once per newly required field so extending the
   stored settings is deliberate.
3. For a sweep, `seed` the draft for the planned workloads. Benchmark
   with `--probe-table` and the same plan. Run `rank` with matching cache
   policy and `--out` pointing to a copy of the full table, so untouched
   bands survive.
4. For a single append, use `git diff --no-index "$table" "$work/SHORTLISTS.json"`
   with the recipe's variables. For a sweep, compare the full table with
   the ranked copy. The writer can refactor templates. Compare the
   `parse_shortlists` results by key and ordered tactics as well as the
   text, then [qualify the final table](#qualify-the-shortlist).
