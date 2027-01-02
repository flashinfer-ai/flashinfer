# Experimental SM120 TP MoE

Owner: Carsty You (`@CarstyYou`). Tracking issue: #11102. Target: review the API
and correctness within four weeks before deciding graduation or removal.

This JIT-only entry supports NVFP4 W4A4 on same-host PCIe SM120 TP2/TP4/TP8.
It does not participate in `MoELayer` automatic backend selection. The public
types currently live in this experimental package while the TP-specific API
is reviewed.

The package contains `config.py`, `layer.py`, and `tuner.py`; the `kernels/`
directory contains the paired FC2 host/device modules, PCIe communication,
`routing.py` for routing/Q0/FC2 preparation, and the column-band scheduler. Only Config and Layer are
exported by the package.

```python
from flashinfer.experimental.sm12x_moe_tp import Sm12xMoETpConfig, Sm12xMoETpLayer

config = Sm12xMoETpConfig(
    num_experts=E, hidden_size=H, local_intermediate_size=I_local,
    top_k=K, max_total_tokens=capacity, output_layout="replicated",
)
layer = Sm12xMoETpLayer(tp_group, config, prepared_weights, device=device)
layer.warmup(T, with_shared=False)
y = layer.forward(x, topk_ids, topk_weights, shared_out=None, out=output)
layer.destroy()
```

`prepared_weights` is a prepared `SM12xNvfp4Config` tensor dict or an existing
`MoEWeightPack` native view. Weight global scales are FP32 `[E]`; input global
scales are FP32 `[1]`. Canonical W1 uses `[gate, up]`. Scale-factor storage is
128x4 swizzled E4M3, accepted as FP8 or raw uint8 bits. Weights are borrowed.
SwiGLU (including limit), SiTU, and ReLU2 are supported.
Routed Q0 uses precise round-to-nearest division before FP4 conversion.

Input is replicated contiguous BF16 `[T,H]` with int32 IDs and FP32 routing
weights `[T,K]`; `-1` IDs denote padding. H and the local intermediate width
must be positive multiples of 128. Shared output, when supplied, is a
rank-local BF16 `[T,H]` TP partial added before reduction.

`output_layout="sharded"` selects ReduceScatter and returns
`[ceil(T/TP),H]`. Invalid tail rows contain positive zero. Both layouts accept
non-aliasing, contiguous, 16-byte-aligned caller-owned `out`. Otherwise output
is borrowed until the next call. Consumers can compose the sharded output
with `flashinfer.comm.PcieIpcAllGatherWorkspace`, including
row-local operations between RS and AG, in the same CUDA Graph.

Construction, warmup, tuning, and destruction are collective. Forward calls
must use identical token counts and plans in the same order on every rank.
Use one ordered stream per layer; Graphs must not replay concurrently with
other uses of that layer. Warm up every token count and the `shared_out=None`
buffer before capture. Stream rebinding is explicit and outside capture.
If destruction raises, forward remains closed. Keep the TP group alive and
retry destruction collectively to release any remaining IPC mappings or
owned control group; released resources are not released again.

Only explicit `tune` searches the six FC2 `(BM8/16, release512/1024/2048)`
choices for small batches (`T < 1024`) or the three column-band Copy Engine
ring choices `(BM128, B=1/2/4)` for large batches (`T >= 1024`, when `H/B` is
128-aligned with a power-of-2 count of 16-byte packs); FC1 retains its core
heuristic. Each candidate measures the full
prefix and fused FC2 in a 20-call CUDA Graph; the objective is the median
of per-sample slowest-rank CUDA Event latency. WORLD gets an owned Gloo
control group; TP subgroups require an explicit ordered Gloo `tune_group`.
Failed tuning restores the previously selected plan, or leaves the token
count unwarmed if it had no previous plan.

```python
from flashinfer.autotune_cache import MeasurementPolicy, autotune_v2

policy = MeasurementPolicy(execution_mode="cuda_graph", cold_l2=False)
with autotune_v2(mode="tune", cache_root=cache_dir, measurement_policy=policy):
    plan = layer.tune(x, topk_ids, topk_weights)

# On a new serving instance, with the same policy and capacity/device identity:
with autotune_v2(mode="replay", cache_root=cache_dir, measurement_policy=policy):
    serving_layer.warmup(T, with_shared=False)
```

Warmup only reads records and compiles; it never searches. Forward requires
explicit warmup or tuning for its token count and never enters a tuning
protocol or host collective. Legacy v1 JSON
autotune files do not persist these protocol records. `config.plan` accepts a
fixed versioned JSON-safe dict and takes precedence over cached plans.

Sharded input and prefill chunking are not supported in this release.
No end-to-end application speedup
is claimed before the final implementation is validated and measured.

Validation entry points (run from the source checkout):

```bash
python -m pytest tests/cpu/test_sm12x_moe_tp_api.py
torchrun --standalone --nproc-per-node=2 -m pytest -x tests/experimental/test_sm12x_moe_tp_nvfp4.py
torchrun --standalone --nproc-per-node=4 -m pytest -x tests/experimental/test_sm12x_moe_tp_nvfp4.py
torchrun --standalone --nproc-per-node=8 -m pytest -x tests/experimental/test_sm12x_moe_tp_nvfp4.py
torchrun --standalone --nproc-per-node=2 examples/experimental/sm12x_moe_tp_nvfp4.py
```
