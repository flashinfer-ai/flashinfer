# Experimental PRQ2 W2A16 and W2A4

This experimental extension decodes PRQ2 compact seeds and signed E4M3 scales inside existing B12X matrix kernels.
It supports fused routed ReLU2 MoE and dense shared-expert projections with BF16 activations.
The A4 routed kernels also support gated SwiGLU (`silu`) and GeGLU (`gelu_tanh`) experts.
It does not add an automatic backend selection rule.
A runnable example (dense GEMM and fused MoE, A16 and A4) is `examples/experimental/b12x_prq.py`.

## Opt-in and entry points

This extension follows the experimental contract in `flashinfer/experimental/README.md`.
Using it is an explicit opt-in: callers name the format (`recipe="prq1" | "prq2" | "prq3"`,
`PackedSource(format="prq2")`) in the experimental B12X API (`b12x.gemm.blockscaled`,
`b12x.moe.fused_moe`). No stable API and no `backend="auto"` selection reaches it, so
`FLASHINFER_ALLOW_EXPERIMENTAL_AUTO_BACKENDS` does not apply, and nothing is registered in `flashinfer/aot.py`.
The one core entry point is `flashinfer.b12x_blockscaled.mm_nvfp4_input(values, scales, rhs, *, plan, out=None,
workspace=None, stream=None)`, an `@flashinfer_experimental_api` that emits an `ExperimentalWarning` once and
delegates to `b12x.gemm.blockscaled.mm_nvfp4_input` (NVFP4 activations that the caller quantized, see
"Explicit W2A4 mode"). An installed wheel provides the `b12x` package (extra `flashinfer[b12x]`); in a source
checkout without an editable install, put `flashinfer/experimental/b12x/_compat` on `PYTHONPATH`.

Seeds are uint8 bytes of the little-endian seed words of each row: `[N,K/8]` (P1), `[N,K/4]` (P2), `[N,3K/8]` (P3).
A uint16 or int32 seed tensor is refused; `seeds.view(torch.uint8)` gives the expected bytes.

The routed source is `PackedSource(format="prq2", prq2_group_size=128)` with `PRQ2Weights`.
The routed path supports groups of 16, 32, 64, 128, and 256 weights.
For P1, P2 and P3, A16 decode shares the packed A4 planes. Each group stores one signed E4M3 scale byte.
Hidden and intermediate sizes must be divisible by 128. Gated A4 row planes also take I % 128 == 64:
FC2 G64/G32/G16 everywhere, G128 FC2 rows (scales `[E,H,ceil(I/128)]`, a partial last group) only in the
fused W4A16 loop, up to 1024 tokens (larger capacities fail at plan time). H % 128 == 64 is not supported
(H is also the FC2 N of the 128-wide A4 tiles). The A16 paired planes keep H/I % 128.
The dense recipe is `prq2`, with K divisible by 64 and N divisible by 8.
Dense P2 (`prq2`), P1 (`prq1`) and P3 (`prq3`) take scale groups 16, 32, 64, 128 and 256; the scale shape `[N,ceil(K/G)]` selects the group.
P1 seeds expand through one of three LCG codebooks, chosen per weight: `pack_weight(..., p1_codebook="dual32" | "lcg64" | "knuth64")`
for dense layers and `PackedSource(p1_codebook=...)` for routed experts (`dual32` by default). The environment variable
`B12X_PRQ1_PRNG` only changes that default for weights packed without a codebook; it is a test override, read when a weight is packed.
G256 stores one byte per row per K256 tile. G64, G32 and G16 keep the metadata as `[K/128,N,128/G]` signed E4M3 bytes (codecs `prq2_g32`, `prq2_g16`, and so on).
Dense K tail (K % 256 != 0): every block of B rows (B = 128 if N % 128 == 0, else 8) stores its whole K256
blocks as before, then the tail as K64 units `[K%256/64, B, row_bytes/4]`; the metadata stores the whole units,
then one partial unit `[N, ceil((K % unit) / G)]` (flat bytes, no padding). K % 256 == 0 programs are unchanged.
Stock B12X NVFP4 dense also takes K % 64 (unswapped TMA path).
A16 reads one scale byte per group. A4 gives each K16 block its own SFB byte (G32 repeats a byte twice), and each FP4 word takes the sign of its group.
The dense-only codec resolver preserves the generic block-codec registry.

G128 decode uses K128/N128 tiles for the qualified M8 plan.
Full prefill uses K64/N256 with an M64 block and four stages.
The K64 path retains one complete G128 scale group across adjacent K tiles.
Other scale groups retain the previous tile restrictions.

A16 decode (M <= 16) with N divisible by 128 and K by 256 uses N128/K256 GEMM tiles
(M8 rows up to 8 tokens, M16 above, no split-K) for P1, P2 and P3 at every scale
group; P2/P3 use them when the N128 tiles fill at least half of the SMs.
Otherwise, for M1, PRQ2 selects SIMT when N >= K.
The SIMT path decodes the seeds and signed scales in registers.
Prefill retains its existing GEMM selection.
The explicit SIMT configuration also supports M2, M4, and M8.
Automatic SIMT tuning candidates remain limited to M1.

## Scope for new models

| Path | Admits | Outside the scope |
|---|---|---|
| Routed experts, A16 and the A16 cutoff of A4 plans | ReLU2, SiLU, GELU-tanh; BF16 I/O; H and I divisible by 128 (FC2 G64: H by 256, I by 64; A16 cutoff of A4 plans: I by 64) | Clear error |
| Routed experts, A4 | ReLU2, SiLU (SwiGLU), GELU-tanh (GeGLU); BF16 I/O; H divisible by 128; I by 128 (gated: by 64; G128 FC2 at I % 128 == 64: fused loop, N <= 1024); gated FC1 rows up-first (`w13`) | Clear error (H % 128 == 64 at plan_weights, capacity above 1024 at plan_execution) |
| Gated A4 micro (M1 to M8) | Any shape the generic micro kernel admits | Packed M1 kernel: ReLU2 only |
| Gated A4 dynamic and staged prefill | Staged phases (dynamic M128, `nvfp4_materialize_intermediate=True`, shared input) at any M, with the atomic or the fixed-order (deterministic) route sum; monolithic dynamic kernel at M16 to M128 tiles | PRQ2 runs separate gate and up passes; the fused M16/M32 gate-up pipeline is NVFP4 only |
| W2A16 | Scale groups 16, 32, 64, 128 | Clear error |
| W2A4 and hybrid | Matching FC1/FC2 groups of 16, 32, 64, 128 or 256 for P1, P2 and P3, plus 128/64; any A16 cutoff (`a16_max_tokens`, for example 1, 8, 16 or 128) | Clear error (other group pairs) |
| A4 M1 packed micro and explicit direct M1 | M1, H1024, top-k 9, the 12 top-9 pairs below (`_prq2_m1_packed_geometry`) | Generic PRQ2 micro kernel: correct, slower |
| Staged A4 prefill | M1..M131072, H1024, the 29 (experts, intermediate) pairs below, each at its own top-k (9 or 22) (`_prq2_staged_prefill_geometry`) | Explicit request: clear error. Default policy: monolithic dynamic kernel, correct, slower. |
| Dense (shared experts, dense layers) | P1, P2, P3 at G16, G32, G64, G128, G256; K divisible by 64 (K256 blocks + K64 tail units), N divisible by 8; any activation function | Clear error |

To add a staged prefill shape, add its `(experts, intermediate, top_k)` entry to `_PRQ2_STAGED_PREFILL_SHAPES` in `moe/fused_moe/_tuning.py`.
Outside these entries the default policy falls back to the monolithic dynamic kernel for P2 G128 only.
P1, P3 and P2 groups other than G128 have no unstaged dynamic kernel: a ReLU2 prefill above the fused-loop range
at a shape or top-k outside the list fails at plan time with a clear error.
To add a packed M1 shape, add it to `_PRQ2_M1_DIRECT_SHAPES` in the same file.
Each new shape needs a parity case in `tests/experimental/b12x/moe/test_prq2_source.py` and a timing check.
H other than 1024 and top-k other than 9 in the packed M1 kernel are not validated.

The staged ReLU2 scope also admits the expanded-NVFP4 source (`modelopt_nvfp4`) at the same shapes.
The parity tests use it as the control.
PRQ2 W2A16 route-packed prefill uses whole-tile waves, so its output repeats exactly from call to call.
Other W4A16 codecs keep their split-K schedule.

The vLLM integration (checkpoint loading and layer adapters) is maintained in vLLM.

## Gated experts (SwiGLU, GeGLU) in A4

`ActivationSpec(mode="a4", nonlinearity="silu" | "gelu_tanh", io_dtype=torch.bfloat16)` selects gated experts.
`gelu_tanh` is `g * sigmoid(2*sqrt(2/pi) * (g + 0.044715*g**3))`, the HF `gelu_pytorch_tanh` GELU.
GELU-tanh runs in the NVFP4 A4 kernels (micro, dynamic, staged phases) and in the W4A16 (A16) kernel.
`plan_weights` admits it for PRQ2 (A4 and A16), ModelOpt NVFP4 (A4 and A16), and IQ2/Q8_0 block codecs with A16; other sources reject it.
The FC1 seeds are `uint8[E,2I,H/4]` and the scales `E4M3[E,2I,H/128]`, with the up rows first and the gate rows second.
The kernels read the gate and up rows through the same seed decoder as the ReLU2 path.
The staged phase 1 stages both halves; the monolithic kernel stages the up tiles in its separate up buffers.
Without `deterministic_output`, the gated paths use the atomic BF16 route sum, so their output is not bitwise repeatable.
With `deterministic_output=True`, the monolithic path uses the fixed-order route sum, and PRQ2 matches expanded NVFP4 bitwise.
The staged phases admit the fixed-order route sum at the four validated shapes below (`_PRQ2_GATED_STAGED_SHAPES` in `moe/fused_moe/_tuning.py`), for PRQ2 and expanded NVFP4; there PRQ2 also matches bitwise.
The test `tests/experimental/b12x/moe/test_prq2_gated.py` compares each path with expanded NVFP4.
It also compares GELU-tanh with an FP32 reference.

Validated routed shapes `(experts, H, I, top-k)`: Gemma 4 26B-A4B `(128, 2816, 768, 8)` GeGLU,
an E512/I640 model `(512, 2560, 640, 10)` SwiGLU, an E384/I2304 model `(384, 5120, 2304, 6)` SwiGLU.

### Gemma 4: I = 704 with FC2 G64 (no padding)

`PackedSource(format="prq2", prq2_group_size=128, prq2_w2_group_size=64)` keeps FC1 at G128 and gives the routed
FC2 (K = I) one E4M3 scale per 64 weights (2.125 bits per weight on FC2). It requires A4 mode (the A16 cutoff runs
on the same row-major planes), H divisible by 256 and I divisible by 64, so Gemma 4 runs at the true I = 704.
The plan scale format is `prq2_r128_w2g64` (FC1 `prq2_r128`, FC2 `prq2_r64`).
A16 runs FC2 on K64 tiles. The fused A4 loop (N 1 to 128) stages two scale sets per K128 tile and skips the
missing K64 slice of the last tile. Above N 128 the default is the staged phases (`(128, 2816, 704, 8)` in
`_PRQ2_GATED_STAGED_SHAPES`): phase 1 reads the gate rows I rows after the up rows and stages zero scales for rows
past I; phase 2 reads I / 64 K64 units with one G64 scale each. The monolithic dynamic kernel also supports FC2 G64
(separate up and gate row views of I rows, two G64 scales per FC2 slice) but is slower. The micro kernel rejects it.

### Gemma 4: I = 704 padded to 768 (earlier checkpoints)

Gemma 4 has `moe_intermediate_size` 704, which is not divisible by 128.
The PRQ2 checkpoint stores the routed experts padded to I = 768.
The 64 new FC1 rows (up and gate) have zero scales, so they decode to zero weights and give zero activations.
The 64 new FC2 columns then multiply zeros, and the output is unchanged.
The padding is an offline checkpoint step; preparation does not copy or pad weights.
The cost is 768/704 = 1.091 of the routed bytes and the routed FLOPs.
For 30 layers, the routed weights grow from 5.89 GB to 6.42 GB at 2.0625 bits per weight (+0.53 GB).
K64 tiles were not selected: the G128 scale group would cross the I boundary in FC2.

## Explicit W2A4 mode

The routed A4 plan uses the same `PackedSource(format="prq2", prq2_group_size=128)` and four `PRQ2Weights` tensors.
Select `ActivationSpec(mode="a4", nonlinearity="relu2", io_dtype=torch.bfloat16, a16_max_tokens=0)`.
Both M1 decode and prefill quantize activations to NVFP4.
The first projection quantizes the input. The second projection quantizes the ReLU2 result.
The original A16 mode remains available as an explicit control.

A4 preparation retains row-major seed pairs as `int32[E,N,K/16]` and signed scale bytes as `uint8[E,N,K/128]`.
The micro reader expands words in registers.
The monolithic dynamic kernel stages compact seed pairs and G128 scales with TMA.
Its MMA consumers expand weights and hardware scale fragments directly into registers.
The dense A4 kernel uses the same compact staging and register decoding approach.
The micro reader reuses seed-pair loads and the signed scales required for decoding.
These kernels do not materialize complete BF16 weights or add a grouped scheduler.
An explicit staged ReLU2 path uses the existing materialized phase kernels.
Select dynamic M128, grouped internal routes, `nvfp4_share_input=True`, and `nvfp4_materialize_intermediate=True`.
This path requires M1 to M131072 (any engine prefill chunk; a staged capacity plan also runs its short inputs with the same program), H1024, top-k 9 or 22, the listed expert shapes, G128, unit globals (or W2-s / static-scale globals), and deterministic output.
Supported `(experts, intermediate)` pairs are:
`(240,1536)`, `(240,2048)`, `(240,2304)`, `(304,2048)`, `(304,2304)`, `(304,2560)`,
`(368,2048)`, `(368,2304)`, `(368,2560)`, `(432,2304)`, `(432,2560)`, `(496,2560)`,
and for top-k 22 `(256,1280)`, `(256,1536)`, `(256,2048)`, `(256,2304)`, `(256,2560)`, `(320,2048)`,
`(320,2304)`, `(320,2560)`, `(384,2048)`, `(384,2304)`, `(384,2560)`, `(448,2304)`, `(448,2560)`,
`(512,2304)`, `(512,2560)`, and for the E512/I2688 top-22 shape `(512,2688)` and its I-padded form `(512,2816)`. The staged kernels take top-k as a launch argument.

Phase 1 computes FC1, ReLU2, BF16 rounding, and G16 quantization of the intermediate activations.
Phase 2 accumulates the complete intermediate dimension in FP32, applies the route weight, and writes each route output in BF16.
The ordered top-k sum uses FP32 and writes BF16 output.
This native staged arithmetic differs from rounding each I128 partial before accumulation.
The default execution policy remains unchanged.

A planned M1 dynamic launch accumulates BF16-rounded routed contributions in FP32, then writes the caller's BF16 output.
The FP32 scratch pointer must have 16-byte alignment.
Preparation retains the matching kernel variant before graph capture.
Prepared unit (or W2-s / static-scale) globals must remain unchanged while a captured graph uses them.

A4 preparation supplies unit weight globals and unit activation globals by default.
`PackedSource(format="prq2", ..., prq_static_input=True)` together with the `PRQ2Weights` keywords
`w13_input_scale` and `w2_input_scale` (next to the seeds and scales) makes the activation globals static: each is one FP32 value with the ModelOpt meaning `input_scale = A_x / 2688`
(pass `A_x / 2688`, not its reciprocal). The A4 quantizer multiplier is `1 / input_scale` and the epilogue
alpha `G / multiplier` (G = 1 without W2-s), as for ModelOpt NVFP4 checkpoints. One value per projection
keeps the input quantization shared across experts. The A16 decode ignores these scales.
W2-s (routed): `PackedSource(format="prq2", ..., prq_w2s=True)` with the `PRQ2Weights` keywords
`w13_prefill_global` and `w2_prefill_global`, each one FP32 `G = A_w / 2688` per expert (`[E]`).
Dense W2-s packing instead takes one `global_scale` G per weight (`pack_weight(..., global_scale=G)`).
Routed W2-s A4 runs in the staged phases, the fused A4 loop (session plans only; tensor plans run the
dynamic kernels) and the unstaged dynamic tile (P2 with FC1 G128 only); the micro kernel is refused.
W2-s and static-scale preparations store each projection's A4 globals as one `[4, E]` block
(alpha, G, input multiplier, next multiplier); kernels read G and the fused loop's multipliers past the alpha.
Optional FP32 weight scale_2 (as ModelOpt NVFP4 `weight_scale_2`) multiplies the block scales in the epilogue alpha,
in the A16 decode and in A4: `pack_weight(..., weight_scale_2=s)` (one float32 value, not with W2-s) and the
`PRQ2Weights` fields `w13_weight_scale_2` / `w2_weight_scale_2` (float32 `[E]` or one value). With W2-s or
static input scales it multiplies only the alpha (`G * scale_2 / multiplier`), never G. Without it the alpha
has no scale_2 factor (1 for the A16 decode).
Each activation quantizer computes dynamic E4M3 scales for groups of 16 values.
E2M1 payload values have a maximum magnitude of 6. E4M3 block scales have a maximum magnitude of 448.
Unit globals can lose very small values through scale underflow. Values beyond the scale range saturate.
This policy requires model-quality evaluation before checkpoint deployment.

The test helper `tests.experimental.b12x.moe.prq2_validation.expand_prq2_projection` builds an equivalent NVFP4 control.
It folds each scale sign into the payload and repeats each magnitude over eight hardware scale groups.
The control shares both activation quantizers, routing, ReLU2, and projection kernels with the compact path.
These tests compare kernel arithmetic separately from the A4 quantization error against unquantized BF16.
Run the focused A4 GPU checks with:

```bash
python -m pytest -q tests/experimental/b12x/moe/test_prq2_source.py -k w2a4_matches_expanded_nvfp4
```

## Validation boundary

The tests cover compact storage, signed scales, conversion, routed execution, native dense execution, cache reuse,
unchanged IQ2 behavior and output ownership.

The BF16 validation contract (`tests/experimental/b12x/moe/prq2_validation.py`) checks FC1 activation and FC2
weighted contribution intervals.
Each projection uses the explicit budget `K*2**-23/(1-K*2**-23)*sumabs`, with TF32 disabled.
The budget permits FP32 accumulation differences before BF16 rounding.
It is a validation budget, not an ISA guarantee for internal arithmetic, subnormal values, or overflow.
Packed routes and the final slot-order reduction must match exactly.
Cache checks retain bitwise comparisons and ownership checks.

## Focused tests

Use a supported CUDA environment with the B12X compatibility package on `PYTHONPATH`:

```bash
export PYTHONPATH="$PWD/flashinfer/experimental/b12x/_compat:${PYTHONPATH:-}"
python -m pytest -q tests/experimental/b12x/moe/test_prq2.py tests/experimental/b12x/moe/test_prq2_conversion.py tests/experimental/b12x/moe/test_prq2_source.py tests/experimental/b12x/moe/test_prq2_validation.py tests/experimental/b12x/moe/test_prq2_hybrid.py tests/experimental/b12x/moe/test_w4a16_tile_selection.py tests/experimental/b12x/gemm/test_prq2.py
```

### Balanced decode and compatible staged prefill

The packed M1 path uses packed native G16 activations and balanced FC1 tiles.
It retains full-I accumulation, per-route BF16 rounding, and ordered FP32 route summation.
Known M1..M131072/source128 ReLU2 plans use compute-M128 staged phases. Other staged plans retain M64 defaults.
Owned unit activation scales retain version tracking, including under an outer inference-mode context.
Mutation invalidates the scalar-sharing proof during preparation and execution.
Captured graphs require immutable scales. Rebuild and recapture after scale mutation; Python version checks do not run during replay.


## Hybrid: A4 prefill and A16 M1 decode on one weight set

An A4 plan accepts any A16 cutoff `a16_max_tokens >= 1` (the tests use 1, 8, 16 and 128).
FC1 can use G128, or G32 and G16 for P1, P2 and P3.
With the cutoff, the plan has the modes `nvfp4` and `w4a16` and a row scale format (`prq2_r128` at G128).
Calls at or below the cutoff run the W2A16 tensor-core kernel directly on the row-major A4 planes
(P2 seed pairs `int32[E,N,K/16]`, signed scales `uint8[E,N,K/G]`).
Calls above the cutoff run the A4 kernels.
Preparation adds no weight copy: the prepared planes alias the source tensors.

On GB10, the M1 output is bitwise equal to the paired-layout W2A16 kernel, and prefill output is bitwise equal to plain A4.
In isolation, the cold M1 MoE kernel is 20% to 30% slower than the paired layout,
because one row gives only 32 contiguous bytes per K128 tile.
