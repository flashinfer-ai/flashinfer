# Provenance: DeCo-Attention kernels from TensorRT-LLM

This directory is a copy of the DeCo-Attention CuTe DSL kernels of TensorRT-LLM:

- Project: NVIDIA TensorRT-LLM, https://github.com/NVIDIA/TensorRT-LLM (Apache-2.0)
- Path: `tensorrt_llm/_torch/visual_gen/cute_dsl_kernels/blackwell/deco_attention/`
- Commit: `7a44720abe0f72f78f45a9db4cf95d1d443aec77` (the latest commit touching that path when copied)
- Method: DeCo-Attention, arXiv 2611.32035

All credit for the method and the kernels goes to their TensorRT-LLM authors. `README.md` is upstream's own
description of the kernels and their interface. FlashInfer calls them through `flashinfer.deco_attention`
(`flashinfer/deco.py`).

## Edits vs upstream

Every file is byte-identical to upstream, license headers included, except one:

| File | Upstream | Here |
|---|---|---|
| `runtime.py` line 28 | `from tensorrt_llm.logger import logger` | `import logging` / (blank) / `logger = logging.getLogger(__name__)` |

The logger is used once, to log each kernel compilation.

## Re-sync

```bash
SRC=<TensorRT-LLM checkout>/tensorrt_llm/_torch/visual_gen/cute_dsl_kernels/blackwell/deco_attention
DST=flashinfer/cute_dsl/attention/deco_attention
rsync -a --delete --exclude PROVENANCE.md "$SRC"/ "$DST"/
# re-apply the one edit to runtime.py (table above), then:
diff -r --exclude PROVENANCE.md --exclude __pycache__ "$SRC" "$DST"   # must show only the runtime.py logger lines
```

Update the commit above, and run `tests/attention/test_deco_attention.py` on a supported GPU.
