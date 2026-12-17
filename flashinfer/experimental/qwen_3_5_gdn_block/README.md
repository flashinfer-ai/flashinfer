# Qwen 3.5 GDN block (experimental)

**Status: experimental API and experimental backend.** The names, signatures, forms and backends may change or be
removed without deprecation. Calling an entry point of `flashinfer.qwen_3_5_gdn_block` is the opt-in (it emits the
standard `ExperimentalWarning` once); no environment variable is read, nothing is reachable from a stable API's
`backend="auto"`, and nothing is registered for ahead-of-time compilation (JIT only). **No performance claim is made
in this draft**: the tests establish correctness only.

## What it computes

The gated-delta-net sub-layer of a Qwen3.5-style model between its QKVZ projection and its out projection, in one
launch per step. With `Hv, Hk, Dv, Dk, K` = `num_v_heads, num_k_heads, head_v_dim, head_k_dim, conv_kernel`,
`C = 2 Hk Dk + Hv Dv`, V head `h` reading K head `h // (Hv / Hk)`, per token:

```
qkv [C] --causal conv over the slot's history (K taps, each tap product rounded to BF16, FP32 sum) + SiLU--> q | k | v (BF16)
hidden [d_model] --BA projection (ba_weight rows 0..Hv-1 -> b, Hv..2Hv-1 -> a), FP32 dot, BF16--> b, a  (or ba given)
beta = sigmoid(b);  g = -exp(A_log) * softplus(a + dt_bias)            (softplus threshold 20)
q = q / sqrt(|q|^2 + 1e-6) / sqrt(Dk);  k = k / sqrt(|k|^2 + 1e-6)
S = exp(g) S;  S += beta (v - S k) k^T;  o = S q                       (S: [Dv, Dk] per V head, FP32)
o -> BF16;  y = BF16(o * rsqrt(mean_Dv(o^2) + norm_eps) * norm_weight * gate(z))
gate = silu (Qwen3.5) or sigmoid (Qwen4), geometry.output_gate
out = y (bf16 out)  or  FP8_E4M3(satfinite(y * fp32(1 / out_scale)))   (float8_e4m3fn out, static per-tensor scale)
```

A call writes one output, `out`, whose dtype selects it: BF16 `y` or its FP8 quantization. The deprecated `out_bf16`
also receives `y` next to an FP8 `out` (FROST only; prefer a BF16 `out`).

Two forms, each its own plan:

| form | entry point | step | state semantics |
|---|---|---|---|
| decode | `qwen_3_5_gdn_block_decode` | one token per request, `rows = requests` | row `r` reads and writes slot `state_indices[r]` of both pools; the conv history is the slot's `K - 1` columns (oldest first) and becomes `[hist[1:], x]` |
| verify | `qwen_3_5_gdn_block_verify` | MTP verify, `T = 1 + drafts` tokens per request, `rows = requests * T` | per-token state layout: request `n` with `a = num_accepted_tokens[n]` starts from slot `state_indices[n, a - 1]` and writes the state after token `t` to slot `state_indices[n, t]`; its conv slot `state_indices[n, 0]` holds `T + K - 2` columns, the history is columns `a - 1 .. a + K - 3`, and the slot becomes `[old[a : a + K - 2], x_0 .. x_{T-1}]` |

b and a may instead come precomputed: a decode call passes `ba` (`[rows, 2 Hv]`, the BA projection's BF16 output) in
place of `hidden` and `ba_weight`, which then are `None`, and runs a plan built with `ba_input=True`. With `backend=None`
such a plan goes to the first backend of `api.AUTO_BACKENDS` that serves `ba` (cutedsl; `frost` declines it). `qkv`, `z` and `ba` need their last dimension contiguous, a 16-byte-aligned start and a row
stride that is a multiple of 16 bytes (8 BF16 elements), so all three can be views of one projection output
(`[rows, q | k | v | z | b | a]`) without a copy when its row length and each piece's first column are multiples of 8.

A decode row with slot `<= 0`, or a verify request whose source slot `state_indices[n, a - 1]` is `<= 0`, is padding:
zero outputs, no state written (the `cutedsl` BS 1-2 and BS 3-4 optimizations still load slot 0's state for a padding
token and discard it, so slot 0 must exist). A verify slot `state_indices[n, t] <= 0` (`t > 0`) skips that state
write. A live verify request needs `state_indices[n, 0] > 0` and every request carries exactly `T` tokens
(`cu_seqlens[n] = n T`).

## Arguments and layouts

| argument | shape | dtype | layout |
|---|---|---|---|
| `qkv` | `[rows, C]` | bf16 | the projected `q \| k \| v` before the conv; channels contiguous, any 16-byte-multiple row stride |
| `z` | `[rows, Hv, Dv]` | bf16 | the output gate; heads contiguous, any 16-byte-multiple row stride |
| `hidden` | `[rows, d_model]` | bf16 | contiguous; the normed layer input the BA projection reads; `None` with `ba` |
| `ba_weight` | `[2 Hv, d_model]` | bf16 | contiguous; `b` rows then `a` rows; `None` with `ba` |
| `ba` (decode, optional) | `[rows, 2 Hv]` | bf16 | b and a precomputed: columns `0..Hv-1` b, `Hv..2Hv-1` a; columns contiguous, any 16-byte-multiple row stride |
| `A_log`, `dt_bias` | `[Hv]` | fp32 or bf16 | contiguous |
| `ssm_state` | `[num_slots, Hv, Dv, Dk]` | fp32 | each slot contiguous, any 16-byte-multiple slot stride |
| `state_indices` | decode `[rows]`; verify `[requests, T]` | int32 | verify: any row stride |
| `cu_seqlens` (verify) | `[requests + 1]` | int32 | contiguous |
| `num_accepted_tokens` (verify) | `[requests]` | int32 | contiguous, each in `[1, T]` |
| `norm_weight` | `[Dv]` | fp32 or bf16 | contiguous |
| `out_scale` | one element | fp32 | the static FP8 scale (`out = fp8(y / out_scale)`); required for an FP8 `out`, unused (may be `None`) for a BF16 `out` |
| `conv_state` | decode `[num_slots, C, K - 1]`; verify `[num_slots, C, T + K - 2]` | bf16 | a view, oldest column first; FROST verify needs it channel-contiguous (stored `[num_slots, L, C]`) |
| `conv_weight` | `[C, K]` | bf16 | contiguous; tap `K - 1` multiplies the newest input |
| `out` (optional) | `[rows, Hv, Dv]` | bf16 or float8_e4m3fn | contiguous; the one output: `y`, or its FP8 quantization; default: the plan's FP8 buffer, overwritten by its next run |
| `out_bf16` (optional, deprecated) | `[rows, Hv, Dv]` | bf16 | contiguous; also receives `y`, next to an FP8 `out` only; FROST writes both in one launch, cutedsl raises `NotImplementedError` (pass a BF16 `out` instead) |

Every tensor lives on the plan's device (the current CUDA device) and is 16-byte aligned. Device-side values (slot
ids, offsets, accepted counts) are not read on the host; slot ids must be valid in both pools. The dtypes of `A_log`,
`dt_bias` and `norm_weight` are part of a plan, and so are the geometry's `norm_eps` and `output_gate`.

## Plans, the cache and CUDA graphs

`prepare_qwen_3_5_gdn_block(form, geometry=, device=, requests=, tokens_per_request=, backend=, param_dtypes=,
ba_input=)` returns a `Qwen35GdnPlan` keyed by its `Qwen35GdnPlanSpec` (backend, form, requests, tokens per request,
geometry, device, parameter dtypes, whether b and a come precomputed). `backend=None` (the default of `prepare` and
the entry points) takes the first of `api.AUTO_BACKENDS = ("cutedsl", "frost")` that serves the step: on a 1000 W B200
cutedsl was faster than frost on every decode shape both serve, so it serves decode where admitted and frost serves the
rest (verify, more than 128 rows). A functional call without `plan=` also passes over a backend whose registered
`binding_fn` declines its tensors: cutedsl declines the deprecated `out_bf16`, a broadcast (zero row stride) `qkv`,
`z` or `ba`, and a conv pool in neither of its two layouts, so those calls go to frost. When every backend that
serves the step declines the tensors, the call raises `NotImplementedError` naming each decline (no plan is built or
reused). A plan prepared with `backend=None` was chosen without the tensors; if its steps pass any of these, prepare
it with `backend="frost"`. `qwen_3_5_gdn_block_support(..., backend=None)` reports the backend `backend=None` picks
for a step, without the tensors. A
decode call with `ba` uses a `ba_input` plan
(the entry point's cache picks it; an explicit `plan=` must match). `plan.run(**tensors)` checks the tensors against the spec (typed `ValueError` naming the operand),
lets the backend specialize for them when eager, and launches on the current stream. Pass `plan=` to the entry points,
or let them use their LRU (32 plans; `flashinfer.experimental.qwen_3_5_gdn_block.api.clear_plan_cache()` drops it).

CUDA graphs: build the plan and run each binding once eagerly, then capture `plan.run` (or the entry point with a
warm cache). A capture of a cold binding raises `RuntimeError`; a cached plan a graph was captured over is retained past
its LRU eviction until `clear_plan_cache()`. Runs of one plan must be ordered on one stream (the plan's default output
and the backend's scratch buffers and tickets are shared by its runs); runs of different plans may overlap.

`qwen_3_5_gdn_block_support(device, geometry, form, backend="frost", requests=None, tokens_per_request=None,
ba_input=False)` is the init-time predicate: it never raises, and a declined answer carries `kind` (`argument`, `backend`, `form`, `device`,
`dsl`, `geometry`, `shape`) and `reason`. `prepare` applies the same gate: `ValueError` for `argument`,
`NotImplementedError` for the rest.

## The backend interface

A backend registers two callables (`flashinfer.experimental.qwen_3_5_gdn_block.api`) and whether it serves plans
that take b and a precomputed:

```python
from flashinfer.experimental.qwen_3_5_gdn_block import api
from flashinfer.experimental.qwen_3_5_gdn_block.support import Qwen35GdnDecline

def support_fn(device, geometry, form, requests, tokens_per_request, ba_input=False):
    """None = served, else Qwen35GdnDecline(kind, reason). Cheap, no kernel import, should not raise.
    requests / tokens_per_request are None when the caller asks without a step shape; decode passes T = 1.
    ba_input=True (passed only for such plans): b and a come precomputed in ba. A backend registered without
    ba_input=True declines those plans (kind "form") without its support_fn being called."""

def build_fn(spec):  # spec: api.Qwen35GdnPlanSpec
    """Called once per plan, outside capture, after support_fn admitted the spec; may compile and allocate.
    Returns a runner with prepare(inputs) and run(inputs)."""

def binding_fn(tensors):  # optional
    """tensors: the call's qkv, z, ba, conv_state, out_bf16 (unchecked). A Qwen35GdnDecline for a binding the
    runner would refuse, else None; only backend=None consults it, to pass over this backend. Cheap, no kernel
    import, should not raise."""

api.register_backend("my_backend", support_fn, build_fn, ba_input=False, binding_fn=binding_fn)
```

The runner receives an `api.Qwen35GdnInputs` (the checked tensors of the table above; `out` always set, BF16 or FP8,
`out_scale` `None` for a BF16 `out`, `out_bf16` set only next to an FP8 `out`, `cu_seqlens` / `num_accepted_tokens`
on verify only, `ba` set and `hidden` / `ba_weight` `None` for a `ba_input` plan):

- `prepare(inputs)`: before every eager run, never under capture; compile or specialize for this binding (strides,
  alignment) and be cheap when already done. Raise `NotImplementedError` for a binding the backend does not serve.
- `run(inputs)`: launch on `torch.cuda.current_stream()`, write `inputs.out` and, when set, `inputs.out_bf16` (a
  backend that writes one output raises `NotImplementedError` for it in `prepare` and `run`), update
  `conv_state` and `ssm_state` in place with the semantics above (including padding rows / requests). Capturable once
  `prepare` saw an equivalent binding; raise `RuntimeError` under capture otherwise.

A new backend is validated against the same reference: `tests/experimental/qwen_3_5_gdn_block/reference.py`
(`make_case`, `reference`) is backend-independent, and the checks of `test_frost_*.py` apply unchanged to a call with
`backend="my_backend"`.

## The FROST backend

`backends/frost/`: CuTe DSL kernels written for SM100 (cc 10.0) at one geometry, Qwen3.8-27B at TP 1 (`d_model` 5120,
48 V heads, 16 K heads, head dims 128, conv kernel 4). `gdn.py` (`FrostGdnConsumer`, decode: one launch, a cluster of 2
CTAs per V head at one row, 1 from two rows on) and `gdn_verify.py` (`FrostGdnVerify`, verify: the fused speculative
conv, the per-token state layout, no programmatic dependent launch) are ported byte-identical in code from the serving
branch they were validated in (only headers, docstrings and comments changed); `admission.py` is the lightweight gate
and `runner.py` binds a plan's inputs to the two wrappers (whose compiled kernels are shared by every plan that compiles
the same code). The kernels gate the norm with SiLU(z) only (`output_gate="sigmoid"` is declined) and write both an FP8
and a BF16 output: the runner binds the caller's `out` to the one of its dtype and its own scratch buffer to the other
(or, next to an FP8 `out`, the caller's `out_bf16`).

Served: decode at up to 65535 rows (one grid row per request, CUDA's grid Y limit); verify at `2 <= T <= 10` tokens per request for one request and `2 <= T <= 8` from
two requests on, up to 4 requests (the fused conv's envelope; a grid within one wave would admit more, which no current
part reaches), with a channel-contiguous conv pool. The launch policies (CTAs per head, resident CTAs per SM, state-copy
ring depth) follow the device's SM count and were tuned on a 148-SM B200.

## The cutedsl backend

`backends/cutedsl/`: one persistent, warp-specialized CuTe DSL kernel for SM100 (cc 10.0), decode form only, at
16 K heads, head dims 128, conv kernel 4 and 32 V heads (Qwen3.6-35B-A3B and Qwen4-35B-A3B) or 48 V heads
(Qwen3.8-27B); `d_model` any multiple of 256. One CTA of 384 threads per SM, scheduled with cluster launch control. The
kernel works on one (token, v_head) at a time: its two FP32 state tiles (64 head_dim_v rows x 128, 32 KB each).

- the load warp streams each (token, v_head)'s inputs and its two state tiles into shared-memory rings (6 tile stages)
  with bulk copies;
- two helper warps run the conv, the q / k L2 norm, the gates and the gated RMSNorm (gate SiLU(z) or sigmoid(z), a
  compile-time choice), then store the one output: BF16 `y`, or its FP8 quantization (the dtype of `out`, also a
  compile-time choice);
- one compute warpgroup updates the state tiles in place;
- the store warp writes the tiles and the new conv state back;
- a 4-warp BA warpgroup computes each (token, v_head)'s b and a (`hidden ba_weight^T`), every warp a quarter of
  `d_model`.

A `ba_input` plan (b and a precomputed) runs a second kernel built from the same code without the BA warpgroup: the
load warp also copies the token's b and a from `ba` into the input stage and the v helper reads them there (8 warps,
256 threads per CTA; any `d_model`). With the state ring it keeps one compute warpgroup: two compute warpgroups
(384 threads), each on half the rows of every tile, were measured no faster at either geometry and BS 1-128, and
slower by 1.2-2.1 % at 35B with BS 4-8 (B200, SM clock locked at 1965 MHz).

At small batch sizes the `ba_input` kernel uses two optimizations, chosen by the host from the batch size (each
compiles separately; the limits below are for a 148-SM B200):

- BS 3-4 optimization (35B: BS 3-4, 27B: BS 2-3): one (token, v_head) per CTA and no state ring; two compute
  warpgroups (384 threads) each load one tile of the state from global memory into registers at kernel start,
  overlapping the input loads and the conv, and store it back once the norm is done;
- BS 1-2 optimization (35B: BS 1-2, 27B: BS 1): the BS 3-4 optimization on a cluster of two CTAs per (token, v_head),
  one tile each, so each SM moves half the state. Both CTAs run the helpers; the norm's two partial sums of squares
  are exchanged between the CTAs (`st.async`), and rank 0 writes the conv history after rank 1's copy of it landed.

A CTA claims either a whole (token, qk_head), that is its R (token, v_head)s (R = V heads / K heads: one CTA reads the
q / k conv history, convolves it once and writes it back), or a single (token, v_head) (the R (token, v_head)s of a
(token, qk_head) may run on R CTAs; each convolves q / k, and an `atom.inc` ticket per (token, qk_head), which wraps so
that it is 0 between launches, lets the last reader write the new history; each plan owns its ticket array). The host chooses per batch size: single
(token, v_head) claims while BS x V heads <= 1.5 x SMs; above that, whole (token, qk_head) claims, except that when
they leave a last round of at most half the SMs, those are claimed one (token, v_head) at a time. Both conv pool
layouts are served: `[slots, conv_dim, 3]` and channel-contiguous. The batch size is limited to 128 by the load warp's
slot table.

## What is validated

`tests/experimental/qwen_3_5_gdn_block/` (GPU modules skip unless the device is cc 10.0 and the probe serves it):

- `test_support.py` (CPU): geometry form checks (including `output_gate`), typed declines of the probe (which never
  raises; FROST declines the sigmoid gate), the FROST step-shape envelope, typed plan-time errors, the registry and plan
  cache with a fake backend (a BF16 `out` reaches the runner without a scale, `out_bf16` next to an FP8 `out`),
  operand checks (an FP8 `out` without `out_scale`, an `out` of another dtype, `out_bf16` malformed or next to a BF16
  `out`), cutedsl's `dsl` decline without `cutlass.experimental`, `ba_input` plans (FROST's decline, cutedsl's
  admission without the `d_model` rule, the `ba` operand checks, the plan match, a non-bool `ba_input` refused before
  the plan-cache lookup, the capability declared at registration), and that importing the API and probing load no
  kernel.
Every GPU case makes one call per output type (FP8, then BF16 without a scale) on the same inputs.

- `test_frost_decode.py`: rows 1, 2, 3, 4, 8, 16, 64 (padding rows: the last one, slot 0, from two rows on, and the
  middle one, slot -1, from three on); FP32 `dt_bias` / norm weight with a dim-first conv pool; a CUDA-graph replay
  bitwise equal to the eager run; one call writing an FP8 `out` and `out_bf16`.
- `test_frost_verify.py`: requests 1, 2, 4 x T 4, 6 (the last request a padding request from two on, random accepted
  counts), each under the device's launch policy and the 148-SM policy; a CUDA-graph replay; the typed decline of a conv
  pool the fused conv cannot read; one call writing an FP8 `out` and `out_bf16`.
- `test_cutedsl_decode.py`: the 27B and 35B-A3B geometries x BS 1, 2, 3, 4, 8, 16, 32, 64, 128 x both conv pool
  layouts (padding tokens as in `test_frost_decode.py`; on a 148-SM B200 BS 1-4 use single (token, v_head) claims,
  BS 32 whole (token, qk_head) claims with a last round of single ones, the others whole (token, qk_head) claims); the
  sigmoid gate at BS 1, 4 and 32; FP32 parameters with the plan's own FP8 output; CUDA-graph replays bitwise equal to
  the eager run at BS 1, 4 and 32; each with `hidden` + `ba_weight` and with `ba` (with `ba`, BS 1-4 take the BS 1-2
  and BS 3-4 optimizations); the `ba` kernel's path per batch size; the typed refusals of `out_bf16` and of a zero
  row stride; and two plans of one geometry sharing the compiled kernels but not the tickets.

The reference (`reference.py`) is pure torch: the whole chain with the kernels' rounding points, the recurrence in
FP64. Inputs are small-magnitude and seeded; `hidden` in {-1, 0, 1} and `ba_weight` in k/256 make the BA projection
exact before its BF16 rounding, and conv inputs whose exact SiLU lies within 2^-16 of a BF16 rounding midpoint are
moved (the kernels' SiLU uses `ex2.approx`), so the reference's q / k / v equal the kernels'. Tolerances are the ones
the kernels were validated with against the unfused op chain: FP8 bytes agree on more than 99.9% of live outputs, the
BF16 `y` within 2^-6 relative + 1e-3, the conv pool bitwise, written SSM slots within 1e-4 of the FP64 recurrence,
other slots untouched, padding outputs zero; and the FP8 output bitwise equal to the static quantization of the BF16
`y` a second call on the same inputs wrote. The tests pass on a B200 (cc 10.0, 148 SMs) with nvidia-cutlass-dsl 4.8.0 and torch 2.9.1
(cu130).

## Not in this draft (future work)

- The **journaled verify** (`FrostGdnVerify(journal=True)`: one base state per request plus per-token update terms,
  replayed bit-identically by the next verify) and its materialize kernel, which restores the per-token layout for
  readers of that layout. The kernel code is in `gdn_verify.py` but not reachable from the API; exposing it needs the
  materialize kernel ported and a journal-mode tensor in the verify signature.
- Programmatic dependent launch / early release of the next kernel (the verify wrapper's `pdl` / `release` knobs are
  compiled off).
- Verify beyond 4 requests (served elsewhere by a separate speculative conv followed by the verify on convolved
  inputs), other geometries or tensor-parallel shards, SM103, and requests with fewer than `T` tokens.
