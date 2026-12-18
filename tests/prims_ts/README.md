# PrimsTS attention-score tests

The attention-score tests use the public `FP8MQATopKWrapper` and `FP8PagedMQATopKWrapper`. They check returned indices against an FP32 tie-aware reference, -1 padding, error bits, `resolved_backend`, the `out=` contract and argument rejection. The four scripts live in `tests/experimental/attn_scores/`.

- `test_attn_score_prefill_api.py` covers both prefill backends, graph replay with changing inputs and lengths, ties, error bits and replay stress.
- `test_attn_score_decode_api.py` covers paged decode L0 cells, page sizes and batches, TopK and query rows, the one-row raster replay, graph replay, workspaces, ties and replay stress.
- `test_attn_score_tuning_api.py` covers autotuning before capture.
- `test_attn_score_contracts.py` covers the shipped shortlist table, binding coverage of the envelope, the tuner and bench tools, a compile fixture for every packaged offer and compile reuse when per-call sizes change.

`attn_score_reference.py` beside them holds the input builders and the reference. Each script finishes within five minutes with a warm compile cache.

Run the CPU cases from the repository root with an environment that provides PyTorch, pytest and the PrimsTS CUTLASS DSL runtime:

```bash
CUDA_VISIBLE_DEVICES='' CUTE_DSL_ARCH=sm_103a python -m pytest \
  --import-mode=importlib -q -rs --disable-warnings --tb=short \
  tests/prims_ts tests/experimental/attn_scores/test_attn_score_contracts.py \
  tests/experimental/attn_scores/test_selective_topk.py
```

Run the attention-score tests with a supported Blackwell GPU:

```bash
python -m pytest --import-mode=importlib -q -rs \
  tests/experimental/attn_scores/test_attn_score_prefill_api.py \
  tests/experimental/attn_scores/test_attn_score_decode_api.py \
  tests/experimental/attn_scores/test_attn_score_tuning_api.py \
  tests/experimental/attn_scores/test_attn_score_contracts.py \
  tests/experimental/attn_scores/test_selective_topk.py
```

GPU cases skip when CUDA devices are hidden.

## Build the compile fixture inventory

The CPU suite resolves a fixture for every packaged offer from the shortlist
table. To compile them with CUDA hidden, run the tuner separately. Add
`--aot-specs PATH` to also write the inventory.

```bash
CUDA_VISIBLE_DEVICES='' CUTE_DSL_ARCH=sm_103a python -m \
  flashinfer.experimental.attn_scores.prims_ts.tools.tune_prims_ts_attn_score aot \
  --gpu-arch sm_103a --aot-build-jobs 8
```

Each tactic index gets a legal representative on SM100a and SM103a. Decode
compiles its K1, METADATA and K2 stages where present. Prefill compiles its
offered K2 and any schedule preparation. These fixtures track compile
legality. Serving uses its own runtime cache.
