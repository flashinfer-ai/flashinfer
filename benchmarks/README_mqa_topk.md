# MQA TopK benchmark

`bench_mqa_topk.py` compares the public selective TopK
wrappers with dense FP8 MQA logits followed by GVRv2 TopK ("Full + GVRv2") on
identical seeded inputs. It times the complete operation each wrapper serves:

- **Prefill:** `FP8MQATopKWrapper` over contiguous FP8 keys.
- **Decode:** `FP8PagedMQATopKWrapper` over a paged FP8 key pool.

Every run checks each row against an independent FP32 TopK reference before
and after timing.

## Quick start

On an SM100 or SM103 GPU, from the repository root:

```bash
python benchmarks/bench_mqa_topk.py --phase prefill \
  --num-heads 8 --q 8192 --keys 32768 --top-k 512
```

This measures one production-sized prefill cell (one request, 8 heads, 8192
query rows, 32K compressed keys, TopK 512) and prints a Markdown table. Add
`--output results/prefill.json` to keep the raw samples.

Without options, the script measures a small prefill cell with 256 query
rows. It is a quick correctness check; at that size dense Full + GVRv2 is
faster than the selective wrapper.

## Examples

One decode cell, 8 requests of one query row each, over 8192 compressed keys:

```bash
python benchmarks/bench_mqa_topk.py --phase decode \
  --batch-size 8 --num-heads 8 --keys 8192 --output results/decode-one.json
```

Decode with multi-token prediction, 5 query rows per request:

```bash
python benchmarks/bench_mqa_topk.py --phase decode \
  --batch-size 8 --num-heads 8 --keys 8192 --next-n 5
```

Compare two source trees head-to-head (supported for both `--phase prefill` and `--phase decode`, including `--backend primsts` and `--backend cutedsl`):

Each arm builds from its own source tree with isolated JIT caches (`FLASHINFER_WORKSPACE_BASE`, `CUDA_CACHE_PATH`), records compiled stage cubin hashes and launch sources, enforces 0-JIT CUDA-graph capture/replay with SM clock monitoring, checks both arms against the independent FP32 TopK oracle before and after timing, and reports `"identical config"` when compiled cubins, launch sources, and resolved configs match.

```bash
python benchmarks/bench_mqa_topk.py --phase prefill --num-heads 8 \
  --q 8192 --keys 32768 --a-tree ../base --b-tree .
python benchmarks/bench_mqa_topk.py --phase prefill --backend cutedsl \
  --num-heads 64 --q 256 --keys 32768 --a-tree ../base --b-tree .
python benchmarks/bench_mqa_topk.py --phase decode --num-heads 8 \
  --keys 8192 --a-tree ../base --b-tree .
```

Compare two decode tactics on the same input:

Arm B is the public `FP8PagedMQATopKWrapper` route with the `--b-config` tactic
overrides; `--config` applies to both arms. Arm A is the native Full + GVRv2
control, or a second public route with `--a-config`.

```bash
python benchmarks/bench_mqa_topk.py --phase decode --num-heads 8 \
  --keys 8192 --global-pooled --split-kv --b-config inline_balanced=false
```

One prefill cell with 64 heads and a 128K-key context:

```bash
python benchmarks/bench_mqa_topk.py --phase prefill \
  --num-heads 64 --q 8192 --keys 131072 --top-k 512
```

The four prefill cells (H4/H8/H32/H64, 256 rows, 32K keys) or the 60-cell
decode table (B8/B32/B128 x H4/H8/H32/H64 x 2K to 256K keys):

```bash
python benchmarks/bench_mqa_topk.py --table prefill --output results/prefill-table.json
python benchmarks/bench_mqa_topk.py --table decode --output results/decode-table.json
```

Compare both prefill backends of `FP8MQATopKWrapper` (`cutedsl` and
`primsts`) with Full + GVRv2 in one process:

```bash
python benchmarks/bench_mqa_topk.py --phase prefill \
  --num-heads 64 --q 8192 --keys 32768 --compare-cutedsl \
  --timing-protocol natural --layer-only
```

Render a saved result again, without a GPU:

```bash
python benchmarks/bench_mqa_topk.py --summarize results/decode-table.json
```

## Options

| Option | Meaning |
|---|---|
| `--phase prefill\|decode` | Wrapper to measure (default `prefill`). |
| `--table prefill\|decode` | Run the built-in cell list instead of one cell. |
| `--num-heads`, `--top-k` | Query heads and selected keys per row. |
| `--q` (alias `--next-n`) | Query rows per request: default 256 for prefill, 1 for decode. |
| `--batch-size` | Requests per step; batched prefill uses `--backend cutedsl`. |
| `--total-q` | Prefill: split this many query rows equally across `--batch-size` requests. |
| `--deterministic`, `--sort` | Prefill with `--backend cutedsl`: smaller indices win cutoff ties; return ascending indices. |
| `--keys` | Context length in keys after compression. |
| `--kv`, `--compression-ratio` | Context length in original tokens and its compression ratio; use instead of `--keys`. |
| `--page-size` | Decode page size: 32, 64 or 128 (default 64). |
| `--math-mode relu_fast\|relu_strict` | Score arithmetic (default `relu_fast`). |
| `--autotune` | Tune PrimsTS plans before timing, in one construction order (the default without it is both orders, untuned). |
| `--layer-only` | Prefill: time only the per-layer call, not the per-step `plan()` setup. |
| `--timing-scope layer\|step` | Decode: time a later layer of the step (default) or the step's first layer. |
| `--output PATH` | Write raw samples, clocks, source identity and correctness; never overwrites. |

`python benchmarks/bench_mqa_topk.py --help` lists every option.

## Reading the report

The table prints one representative latency per arm (averaging AB and BA
medians before computing ratio and time saved), their ratio A/B, and the
time B saves.

- **Time saved = 100 x (1 - B/A).** Positive means Arm B (the selective
  wrapper or `--b-tree`) is faster; a ratio above 1 means the same.
- Each arm first runs twice for an A/A noise floor, then A before B and B
  before A. By default two fresh processes repeat this with opposite
  construction orders, and the report averages them. Separate AB / BA order
  savings are printed only when the two orders disagree by more than 1%.
- Treat differences under 1% as noise. Count a regression (`BLOCK`) only
  when B loses at least 1% in both orders.
- `PASS` lines mean the correctness check passed. Equal scores may select
  different but equivalent keys.

Prefill reports per-step setup (`plan()`) and the per-layer call separately.
For a model with L indexer layers, the cost per forward pass is
setup + L x layer.

Decode times a later indexer layer by default. The selective wrapper's first
run after `plan()` publishes the step's request bounds, and later layers
reuse them; Full + GVRv2 builds its scheduler metadata in every layer.
`--timing-scope step` times the first, publishing layer instead.

## Requirements

- An SM100 or SM103 GPU, PyTorch with CUDA, and FlashInfer's CuTe DSL
  dependencies:

  ```bash
  python -m pip install --no-build-isolation -e ".[cu13]"
  ```

- `nvidia-smi` on `PATH` for the recorded clocks and power.
- No other compute process on the measured GPU.

The first run compiles kernels. Compilation is outside the timed region but
can take several minutes; later runs reuse the cache under
`FLASHINFER_WORKSPACE_BASE`.

## Troubleshooting

- **Output already exists:** choose a new `--output` path.
- **Out of memory:** use fewer requests or a shorter `--keys`. The decode
  table includes 128 requests x 256K keys and allocates both arms.
- **Unsupported input:** the benchmark accepts head dimension 128, FP8
  queries and keys, and FP32 weights. Decode runs TopK 512 or 2048. The run
  stops with the reason.
- **Unstable timings:** check the recorded clocks and power, and remove
  competing work on the GPU. A power cap can lower clocks on an idle GPU.

## Kernel-level tools

To time or tune individual PrimsTS stages (the sampler, the candidate scorer
and their schedules), or to sweep tactics through the public API, see
[the PrimsTS attention-score tools](../flashinfer/experimental/attn_scores/prims_ts/tools/README.md).
