# SM120 NVFP4 FC2 AR fusion (experimental)

Explicit SM12x opt-in APIs live in `flashinfer.experimental.sm12x_fc2_ar_fusion`,
alongside the backend, column scheduler, IPC communication and fused preparation.
Existing MoELayer backends and automatic dispatch are unchanged.

| Contract | Supported scope |
| --- | --- |
| Hardware | Two or four SM120 GPUs on one host with peer access |
| Input | Core SM12x canonical NVFP4 Q1 and weights; positive packed capacity |
| Output | Complete rank-ordered BF16 TP sum of routed output plus shared partial |
| Shape | Positive token count; hidden/intermediate sizes divisible by 128 |
| Tactics | BM 8/16; BN/BK 128; four stages; ready columns 512/1024/2048 |
| Graph | Warm up first; capture Prepare and execution on the same stream |
| Lifetime | Collectively create/destroy workspace outside capture; retain metadata |
| Tuning | Explicit collective tuning; Gloo control group with ordered TP ranks |

`shared_out` is required and must be ready on the calling stream. Do not add the
shared output or run a TP reduction again after this op. Preparation can either
build a worklist from an existing expert prefix or be fused into route metadata;
both reuse core metadata JIT bodies. Choose BM before producing the worklist.

Import the explicit API from this package:

```python
from flashinfer.experimental.sm12x_fc2_ar_fusion import fc2_ar_fusion
```

Run the example from the repository root:

```bash
torchrun --standalone --nproc-per-node=4 examples/experimental/fc2_ar_fusion.py
torchrun --standalone --nproc-per-node=4 -m pytest -x tests/experimental/test_sm12x_fc2_ar_fusion_nvfp4.py
pytest tests/cpu/test_fc2_ar_fusion_api.py
```

## Explicit API contracts

| Entry | Requirements and result |
| --- | --- |
| `create_fc2_ar_fusion_workspace` | Collective same-host SM120 TP2/TP4 creation and destruction, outside capture; one ordered stream per workspace. Rebind only after prior use completes. |
| `select_fc2_ar_fusion_tactic` | Select BM before building metadata. Returns `(BM, release_columns)`; shape fallback does not guarantee minimum latency. |
| `prepare_fc2_ar_fusion` | Takes positive packed capacity and expert prefix; actual work may be zero. Returns int32 worklist/workcount for the same BM. Preallocate and retain buffers before capture. |
| `route_fc2_ar_fusion` | Returns core SM12x metadata. Reuse its allocated workspace in capture and produce Q1 in the same routed row order. |
| `fc2_ar_fusion` | Q1 is uint8 `[rows,I/2]`, weights uint8 `[E,H,I/2]`, canonical expert-padded 128x4 E4M3 SF. Global scales are FP32 `[E]`/`[1]`; routing is int32 with FP32 pair weights. Inputs/output/protocol buffers must not alias. |
| `tune_fc2_ar_fusion` | Explicit collective warmup/tuning outside capture, actual inputs, six tactics, 20-call graphs, median rank-MAX latency. All ranks use matching shapes and policy. Provide an ordered-rank Gloo tuning group for an NCCL workspace. |

Preparation must precede every execution call, including eager calls, on the
same stream/capture and with the same BM. Capture must contain both Prepare and
execution. Compile/warm up first. The workspace owns routed/output and protocol
buffers, but does not own input tensors or returned metadata. Retain input,
metadata and workspace buffers for the captured graph. The normal call performs
no host collective or D2H validation. `out` defaults to the workspace's active
output view. `shared_out` must be contiguous BF16 `[num_tokens,H]`, a required
rank-local shared-expert partial ready on this stream. The complete result
already includes shared add and the TP reduction.

Tuning uses no synthetic routing or shape bucketing and caches the selected
tactic in the workspace. Normal execution only reads that local cache.
Cold-L2/eager/CUPTI measurements and replay overrides are not supported. Errors
propagate before installing a winner; missing ranks or lost contexts remain
subject to the process-group/external execution timeout.

Owner: @CarstyYou. Tracking issue and graduation target release are pending;
these must be supplied before requesting Experimental Track admission. Graduation
requires upstream review of the collective workspace/capture contract, GPU CI,
and representative latency and memory evidence. This local integration does not
register the feature for AOT or select it from a stable backend.
