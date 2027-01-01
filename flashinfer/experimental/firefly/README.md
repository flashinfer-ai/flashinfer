# Firefly: NVFP4 routed MoE for SM100 / SM103 / SM107 (experimental)

This backend is experimental and may change or be removed without
compatibility guarantees. Listing `FireflyNvfp4Config()` among the
`MoEConfig` backend candidates (`flashinfer.fused_moe`) is the explicit
opt-in and emits FlashInfer's experimental backend warning once. Firefly is
never part of the default candidate list: a `MoELayer` that does not list it
never selects it. Once listed, it takes part in `MoELayer`'s selection like
any listed backend: with other eligible candidates whose weight views are
prepared, the layer times each one (CUDA graph replays) and keeps the fastest
per input shape, which can be Firefly; the autotuner has a single tactic to
choose for it. Tracking issue: flashinfer-ai/flashinfer#9994.

Firefly runs the routed experts of a MoE layer on datacenter Blackwell and
Rubin (tested on B200/SM100, GB300/SM103 and VR NVL72/SM107) from per-token or per-tensor NVFP4
activations and NVFP4 weights, with CuTe DSL kernels that choose their schedule from the
batch size (from 1 token to `tune_max_num_tokens`). On SM107 the schedule has its own
rules: two 128-row weight blocks per tile in the short batches' GEMMs except by die (at up to 32 tokens
per tile from H = 2048 the gate/up with K tiles of 256 and the down with its stages in the
327 KB of shared memory a CTA can use on SM107, as the down from M = 2 before its weight
pairs), MMAs of K 128, the 1-CTA gate/up's weights without the 256 B L2 promotion,
token-major down pairs over 512 weight rows per pair tile (the activation box read once
for two N tiles through the MMA's A collector, in SM107's 576 TMEM columns:
0.92-1.02x the time in short bursts, 0.96-1.01x at the power limit,
`schedule_sm107.wide_down_pairs`) and other CTA-pair limits in the long batches', and
fewer batches on the direct path (`moe.py`).

## Contract

| | |
| --- | --- |
| Weights x activations | NVFP4 x NVFP4, per-token (`QuantConfig(per_token_scale=True)`) or per-tensor (`per_token_scale=False` or `None`) activation scales |
| Activation pack | `uint8 [M, H/2]` E2M1 values (even element in the low nibble), linear `float8_e4m3fn [M, H/16]` block scales; per-token: `float32 [M]` per-token scales, x ~ e2m1 * block scale * per-token scale; per-tensor: a unit global scale, x ~ e2m1 * block scale (a calibrated activation scale is folded into the view's per-expert `w1_gs`, as other backends fold it into `w1_alpha`) |
| Routing | pre-routed (`PackedPrecomputed` or `UnpackedPrecomputed`): `int32 [M, top_k]` ids, `float32` / `bfloat16` / `float16 [M, top_k]` weights used as given; ids outside this rank's experts (negative ones included) are skipped; each token's ids must name distinct experts, as a top-k selection does (not checked, which would take a device-to-host sync per call: repeated ids cause no out-of-bounds access, but their result is unspecified) |
| Activations | `SwiGLU(alpha, beta, limit)`, `SwiGLUStep`, `GeGLU`, `GeGLUTanh`, `SiTU` (no `clamp_limit`), `ReLU2` |
| Finalize | `do_finalize=True`; `use_fused_finalize=False` sums the top_k rows in a fixed FP32 order (deterministic), `True` adds them into the output from the down GEMM (BF16 atomics / bulk reductions, not deterministic; one BF16 rounding per add, so the error grows with top_k: relative RMSE about 0.004 at top_k 8 and 0.007 at 32, as FlashInfer's `cute_dsl` fused finalize, against about 0.0025 unfused) |
| Expert parallelism | `local_expert_offset` / `local_num_experts` (the output is this rank's partial sum) |
| PDL | `ExecutionConfig(enable_pdl=)` (default on) |
| Shapes | H % 256 == 0, I % 128 == 0, 1 <= top_k <= min(E, 32), E <= 1024 |
| Output | BF16 `[M, H]` |
| Not supported | NVFP4 4over6, fused shared experts, `do_finalize=False`, in-kernel routing (`FromLogits`) |

The intermediate (the activation's output, rounded to BF16) is quantized to
NVFP4 with E4M3 block scales only (the second-level scale is 1), except on the
per-token direct path: M <= 4 with a gated activation, I = 512 or 768 and
H >= 512 (512 <= I <= 768 and I % 256 == 0), which uses a per-token scale as
well. Every other shape and batch size (e.g. M = 2 at H = 1024, I = 640) uses
block scales only.

The weight view is Firefly's own (gate/up rows interleaved per 8, block
scales swizzled 128x4, one FP32 global scale per expert from its amax): build
it with `FireflyNvfp4Config.prepare_weights` from the canonical BF16 experts
and register it under `"firefly_nvfp4"`.

On SM107 with two locality domains (the two dies, each with its own memory),
`prepare_weights(localize=...)` stores each expert's first half of rows
(gate/up: the gate and up rows of the first I / 2 outputs; down: the first
H / 2 output columns) in die 0's memory and the second half in die 1's, as
`[2, E, N / 2, ...]` tensors in one virtual address range
(`weights.localize_weights`; N a multiple of 512, else that GEMM keeps the
ordinary layout): `"split"` (or `True`) as their only copy, `"copy"` next to
the ordinary weights. Where `schedule_die.die_schedule` holds, the grouped
GEMMs read that layout and run each half's tiles on the SMs of the die that holds
it (the die of each SM is probed once per device, `locality.sm_table`), with
the same output bits: on short batches whose expected weight bytes reach
200-300 MB the weight-major GEMMs, 0.76-0.90x the time of the ordinary weights
on the larger test shapes; on long batches the token-major GEMMs and the CTA
pairs (H >= 4096, else up to 256 routes per expert), 0.82-0.94x at M =
2048-4096 and 0.95-0.98x at the power limit at M = 16384 on the larger shapes.
The short batches' GEMMs by die take one 128-row weight block per tile, not
the weight pairs of the ordinary weights (`schedule_sm107.weight_pair_gate_up`,
`weight_pair_down`: 0.92-1.01x the time of the pairs at M = 1-2048, geometric
mean 0.98), and at H >= 4096 size their stages for the 327 KB
of shared memory a CTA can use on SM107 (`schedule_die.die_cta_smem`; with
the fused finalize only the gate/up, from H 5120): up to 0.94x the time. So
do the long batches' 1-CTA down GEMMs by die (`schedule_die.die_long_down_smem`;
fused at bn 256), and at H >= 4096 after a 1-CTA gate/up the down runs 1-CTA
rather than as CTA pairs (`die_long_down`): 0.95-0.985x at M = 1024-8192.
With `"copy"` every other kernel reads the ordinary weights, so no batch size
is slower; the cost is twice the weight memory. With `"split"` (one copy) the
other kernels read the split layout, each tile from one die's memory, half the
CTAs from the other die's: so the short batches always run by die
(`die_schedule(split)`), the unit direct path keeps only about one wave of CTAs
(`schedule_die.split_direct`, else the grouped path; the per-token direct
path of 512 <= I <= 768 has no such limit: with split weights, H >= 3840 at
I = 768, it stays direct through M = 4 whatever its CTA count), and experts
under 4 MiB keep the ordinary layout (`split_layout`; theirs would be 2-19%
slower at M = 4-32). On the test set's six shapes with experts of at least 4 MiB, `"split"`
is 0.894-0.896x the time of the ordinary weights (geometric mean over M = 1-16384;
per-token and per-tensor, both finalize settings), at most 1.021x. Elsewhere
`localize` is ignored; the default is `False`.

On SM100 / SM103 GPUs whose driver reports two locality domains (GB200 and
GB300 do; reading them needs cuda-bindings 13.4 or later) `localize` takes the
same layouts. There a die's own memory answers sooner but streams no faster, so
only the long batches of experts of at least 4 MiB run by die
(`schedule_die.long_by_die`: the token-major GEMMs, the CTA pairs and the
weight-major down, mostly with the plan of the ordinary weights; by die the
gated gate/up keeps nearly full CTA pairs token-major below H = 5120
(`DieRules.gate_up_w256`), SM103 runs neither GEMM as weight-major pairs at
128-130 routes per expert (`DieRules.w256_low_band`), and the gate/up of a
non-gated activation from 128 routes per expert reads the split layout
off-die). The traffic between the dies' L2 caches then
nearly vanishes and at the power limit the SM clock runs higher (8-27% at the
same power). With `"split"`, on the test set's six shapes with experts of at
least 4 MiB at M = 2048-16384, the time against the ordinary weights
(per-token and per-tensor, both finalize settings):

| GPU | short bursts | at the power limit |
|---|---|---|
| GB300 | 0.94-0.995x (Qwen3.8-2.4T at M = 16384 unfused 1.01-1.025x) | 0.93-0.999x |
| GB200 | 0.90-1.00x | 0.90-1.00x |

The short batches and the direct path read the split layout off-die (the
direct path's CTAs alternate between the two halves): 0.99-1.01x at
M = 8-1024, at M <= 4 up to 1.025x (Nemotron 3 Ultra at M = 1; Qwen3.8-2.4T
at M = 4 1.01x); `"copy"` leaves them on the ordinary weights, for twice the
weight memory.

So on SM100 / SM103 `localize` pays where the long batches carry the time:
experts of at least 4 MiB (`DIE_LARGE_EXPERT`; smaller ones keep the ordinary
layout and gain nothing), batches long enough for the long-batch path
(`schedule.select_schedule`: M x topk >= 8192 and enough routes per expert;
M >= 2048 on the test shapes), and most where the GPU runs at its power
limit (sustained large batches, as in prefill; geometric mean 0.955-0.97x
over the cells that reach the power limit, M >= 2048 and a few at 1024;
over all M = 1-16384 in short bursts 0.993-0.997x). A workload that is
mostly M <= 4 (decode) gains nothing and pays up to 2.5% with `"split"`;
`"copy"` avoids that if the memory is there.

A requested layout is not guaranteed on SM107 either: where the SM-to-die
probe fails (`locality.sm_table` returns None) the view keeps the ordinary
layout, and a projection (gate/up or down) whose split tensors cannot be
allocated in the dies' memory, or do not read back there
(`locality.split_empty`), keeps its ordinary tensors. A 4-D `view["w1"]` /
`view["w2"]` (`"split"`) or a `"w1d"` / `"w2d"` key (`"copy"`) shows what was
placed. The split tensors are driver memory: once they are freed it stays
mapped until the next weight preparation or localization on that device
(which releases it before quantizing), or a call of
`flashinfer.locality_domain.release_deferred(device)` (no argument: every
device) outside any CUDA graph capture on the device (the
release synchronizes the device, which would break a capture on any of its
streams, so it does not happen at garbage collection).

## Usage

```python
from flashinfer.fused_moe import (
    BackendOptions, ExecutionConfig, ExpertConfig, FireflyNvfp4Config,
    MoEActivationPack, MoEConfig, MoELayer, MoEWeightPack, QuantConfig,
    QuantFormat, RoutingConfig, SwiGLU,
)

config = MoEConfig(
    routing=RoutingConfig(num_experts=E, top_k=K),
    quant=QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4,
                      per_token_scale=True),
    experts=ExpertConfig(intermediate_size=I),
    activation=SwiGLU(),
    execution=ExecutionConfig(tune_max_num_tokens=max_tokens),
    backend=BackendOptions(candidates=(FireflyNvfp4Config(),)),
)
weights = MoEWeightPack()
weights.prepare_for("firefly_nvfp4", FireflyNvfp4Config.prepare_weights(
    w1_bf16, w2_bf16, num_local_experts=E, hidden_size=H,
    intermediate_size=I, activation=SwiGLU()))
layer = MoELayer(config)
out = layer(MoEActivationPack(hidden_states_q=q, hidden_states_scale=sf,
                              topk_ids=ids, topk_weights=w,
                              per_token_scale=gs), weights)
```

Per-tensor activations: `per_token_scale=False` in the `QuantConfig` and no
`per_token_scale` in the pack; the kernels then load no row scales (except the
gate/up of small batches without a scatter and the long batches' weight-major
gate/up pairs, which read a constant vector of ones: they are faster that way).
The output equals a per-token call with every per-token scale 1.

One runner serves every batch size up to `tune_max_num_tokens` with one
workspace and every layer of the same shape (the weights come with each
call). The first call of a batch size compiles its kernels. Before capturing
a CUDA graph, call (or let `MoELayer` prepare) each batch size with each
routing-weight dtype the capture uses (FP32, BF16 or FP16 weights take
separate kernels); for M <= 4 (the direct GEMMs) use the same weight tensors as
the capture, since their TMA descriptors are built per weight tensor on first
use, which a capture cannot do (a missing one raises `RuntimeError`). The
layer's first call (which allocates and zeroes its workspace) must also come
before any capture, or it raises `RuntimeError`.

## Package layout

| Module | Content |
| --- | --- |
| `moe.py` | `CuteMoE`: plans, workspace and launch sequence |
| `schedule.py` | the schedule rules (tuned on SM100): path and tiles per batch size (`select_schedule`), CTA pairs, L2 hints, tile claiming |
| `schedule_sm107.py` | SM107's own rules on top of them: weight pairs, K-128 MMAs, CTA-pair limits |
| `schedule_die.py` | the die schedule over weights split on the dies' memory (`DieRules`: SM107's and SM100 / SM103's decisions) |
| `router.py` | `SelectExperts`: reads the routing, counts and ranks the routes per expert |
| `placement.py` | `ScanCounts` (long batches), L2 prefetch |
| `scatter.py` | `Scatter`, `ScatterChunks`: row placement and copies; `BlockScales`: the activation block scales in the MMA's layout for the weight-major gate/up pairs |
| `gemm.py` | `GroupedGemm`: the persistent, warp-specialized grouped GEMM (gate/up with the activation and NVFP4 quantization in the epilogue, as CTA pairs in long batches, token-major or weight-major over each pair's live rows; down, optionally with the fused finalize, unfused also as weight-major pairs over live rows) |
| `direct.py` | `DirectGemm`: the M <= 4 path |
| `quantize.py` | `RouteInput`: the direct path's input copy and route weights where the gate/up cannot read the caller's row itself (H > 8192) |
| `reduce.py` | `ReduceRoutes`: the unfused finalize |
| `activation.py` | the activations, accepting FlashInfer's `ActivationConfig` objects |
| `weights.py` | weight quantization and the weight view (`localize_weights`: split copies on two-domain GPUs) |
| `locality.py` | locality domains (SM107; SM100 / SM103 where the driver reports two): the weights' split layout and the SM table, over `flashinfer.locality_domain` (the split allocation, its placement check, the SM-to-die probe) |
| `HANDWRITTEN_PTX.md` | where the kernels use inline PTX and why |

`gemm.py` sets `.maxnreg` on the grouped GEMM through CuTe DSL's private
`CuTeDSL._generate_kernel_attrs` (checked on CuTe DSL 4.8.0 and 4.8.1);
without that method, or if CuTe DSL stops calling it, the grouped GEMM is
launched with the public launch bounds instead (`gemm.launch_regs`).
