# PrimsTS attention-score tools

Offline tools for measuring, tuning and packaging the PrimsTS attention-score
kernels behind `FP8MQATopKWrapper(backend="primsts")` (prefill) and
`FP8PagedMQATopKWrapper` (decode). Serving never imports this package.

Run every command from the repository root with FlashInfer installed in
editable mode. GPU runs need an SM100 or SM103 device; commands marked "CPU"
run with `CUDA_VISIBLE_DEVICES=''`.

Public wrappers follow the caller's `autotune_v2` measurement policy. The
standard policy leaves L2 hot. Use `MeasurementPolicy(cold_l2=True)` to flush
L2 before each tuning sample. Explicit policy fields are part of the persisted
autotune cache identity. Use the same policy when replaying a stored winner.

The benchmark's `--autotune-l2 {hot,cold}` defaults to `hot` and records the
policy in each ranking receipt. The flag affects tactic selection. The
post-selection benchmark uses its own configured timing protocol. The
tuner's `rank --autotune-l2 {hot,cold}` also defaults to `hot` and checks
that the input receipts use the requested policy.

## Examples

Preview a K2 (candidate scorer) sweep without a GPU or a compile (CPU):

```bash
python -m flashinfer.experimental.attn_scores.prims_ts.tools.bench_prims_ts_attn_score \
  --preset decode --num-heads 8 \
  --config k2.tile_kv=128,256 --kv-per-work-item=512 --list-config
```

Time that sweep on a GPU. `Dispatch` is the baseline; arms A, B, ... follow
the cartesian product of the `--config` lists. A run ends with `BENCH_PASS`:

```bash
python -m flashinfer.experimental.attn_scores.prims_ts.tools.bench_prims_ts_attn_score \
  --preset decode --num-heads 8 \
  --config k2.tile_kv=128,256 --kv-per-work-item=512
```

Time the K1 sampler through threshold publication:

```bash
python -m flashinfer.experimental.attn_scores.prims_ts.tools.bench_prims_ts_attn_score \
  --kernel sample --preset decode --num-heads 8 --config k1.num_umma_stages=2
```

Time the whole public chain (K1 to K4) after autotuning, against the band's
top offer on the same inputs:

```bash
python -m flashinfer.experimental.attn_scores.prims_ts.tools.bench_prims_ts_attn_score \
  --kernel chain --preset decode --batch 8 --query-rows 5 --num-heads 8 \
  --kv-len 4096 --compare-top --activities required
```

Check the top offer of every planned band for correctness with tuning off:

```bash
python -m flashinfer.experimental.attn_scores.prims_ts.tools.bench_prims_ts_attn_score \
  --kernel chain --no-autotune --correctness-only --tune-plan PLAN.json --output results/correctness
```

Benchmark the probe bands in isolation. Ranking merges the measured bands into the
existing serving table and preserves all other bands.

```bash
tuner=flashinfer/experimental/attn_scores/prims_ts/tools/tune_prims_ts_attn_score.py
table=flashinfer/experimental/attn_scores/prims_ts/prims_ts_attn_score_configs.json
probe=$(mktemp)
python "$tuner" seed --cell-table "$table" --tune-plan PLAN.json --out "$probe"
python -m flashinfer.experimental.attn_scores.prims_ts.tools.bench_prims_ts_attn_score \
  --kernel chain --autotune --autotune-l2 hot --tune-plan PLAN.json --probe-table "$probe" --output results/shortlists
python "$tuner" rank --cell-table "$probe" \
  --tune-plan PLAN.json --autotune-l2 hot --work-dir results/shortlists --out "$table"
```

The tuner writes one template per architecture, phase and stage block, such as
`sm100f.decode.k1_sample`: the block that shortens the table most, or the most
common block when none does. A block that has every template field stores
`"_template"` plus the fields it overrides, for example
`{"_template": "sm100f.decode.k1_sample", "proposal": "parallel_histogram"}`.
Fields a block leaves unset resolve at bind time. A hand-written template may
inherit another template.

Compile one representative launch of every packaged offer after a table or
kernel change (CPU). Add `--aot-specs PATH` to also write the inventory:

```bash
CUDA_VISIBLE_DEVICES='' CUTE_DSL_ARCH=sm_103a python -m \
  flashinfer.experimental.attn_scores.prims_ts.tools.tune_prims_ts_attn_score aot \
  --gpu-arch sm_103a --aot-build-jobs 8
```

## Modules

| Module | Entry point | Purpose |
|---|---|---|
| `bench_prims_ts_attn_score.py` | CLI | Time K2 (`--kernel candidate`, default), K1 (`--kernel sample`) or the public chain (`--kernel chain`), with correctness checks against a dense FP32 reference. Standalone K1 and K2 timing and oracle checks, plus the autotuned public chain against its top offer. Shared sweep arms, timing protocol, compile-cache lookups and stage reports. |
| `benchmarks/bench_mqa_topk.py` | CLI | Public comparison with Full + GVRv2. Decode also compares tactic overrides (`--a-config`/`--b-config`) or source trees (`--a-tree`/`--b-tree`) and records compiled-cubin identity. |
| `tune_prims_ts_attn_score.py` | CLI | Seed, rank and rewrite shortlist tables (`seed`, `rank`, `format`), compile a fixture per offer (`aot`) and summarize sweep records (`shortlist --metric k1\|k2`). |
| `decode_benchmark_inputs.py` | library | Synthetic paged decode inputs, the native Full scorer control, public decode routes and checks, and the decode row runner. |
| `benchmark_utils.py` | library | Shared timing records, GPU clocks, comparator checks, the prefill Full + GVRv2 control and reference, logging, report rendering and construction-order strata. |
| `aot_fixtures.py` | library | Compiles the tuner's launch fixtures in a CPU process. |

Each CLI prints its full option list with `--help`. To compare the public
wrappers end to end with Full + GVRv2, see
[benchmarks/README_mqa_topk.md](../../../../benchmarks/README_mqa_topk.md).

## Decode METADATA offers

Each decode offer can store `"inline_meta": false` alongside its stage blocks to
use separate METADATA. Omit the field to use the default layout. The binder
resolves the K2 geometry as it would with the field absent, then applies the
METADATA layout and checks that it fits. Generated pairings keep this choice
with `k2_candidate`. Use `--config k2.inline_balanced=false` to explore this layout
in the benchmark. The tuner writes it as `inline_meta` when storing the offer.
