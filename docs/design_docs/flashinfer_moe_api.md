# FlashInfer Unified MoE API

*Design Document  ·  v0.1  ·  March 2026*

## 1. Motivation

FlashInfer currently exposes MoE functionality through a family of flat, positional-argument functions:

```
trtllm_fp4_block_scale_moe(routing_logits, routing_bias, hidden_states,
    hidden_states_scale, gemm1_weights, gemm1_weights_scale, gemm1_bias,
    gemm1_alpha, gemm1_beta, gemm1_clamp_limit, gemm2_weights, ...)
# 30 positional arguments. Backend selected by function name.
```

Problems this creates:

- Users must know which backend (cutlass vs trtllm_fp4 vs trtllm_fp8) to call for their hardware and quant config
- 30-argument flat signatures are error-prone — type mismatches at param 18 are silent until C++ segfaults
- Three near-identical functions for fp4 / fp8 block / fp8 per-tensor diverge over time
- No autotuning — optimal backend varies by batch size, hardware, and routing config
- No component benchmarking — impossible to attribute latency to routing vs gemm vs finalize
- No repro tracing — user-filed issues require manual reconstruction of call site

## 2. Design Principles

- Config is pure data — frozen dataclasses, no behavior, serializable via repr()
- Frontend owns the schema — backends are consumers
- PyTorch-familiar surface — follows nn.Module / F.functional pattern
- TVM FFI end-to-end — structured objects cross the C++ boundary, no positional arg counting
- Immutable by default — use dataclasses.replace() for variants, never mutate

### Example Overview

```
# --- Define config once ---
config = MoEConfig(
    routing=RoutingConfig(
        num_experts=256,
        top_k=8,
        method=RoutingMethodType.DeepSeekV3,
    ),
    quant=QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4),
    experts=ExpertConfig(intermediate_size=2048, local_num_experts=32),
    backends=[TrtllmFp4Config(extra_backend_params...)],
)
# --- Find possible backends ---
backends = MoELayer.find_backends(**config)
# this contains {"trtllm_fp4":TrtllmFp4Config()}
# or {"trtllm_fp4":"unsupported reason..."}
# more modification to the backends' parameters could be done here
backends = {"trtllm_fp4": TrtllmFp4Config()}
# --- Prepare Inputs Data ---
weight_pack = MoEWeightPack()
# the data is possibly obtained through helper functions then added here
weight_pack.prepare_for("trtllm_fp4", trtllm_weights)
act_pack = MoEActivationPack(
    hidden_states_q=trtllm_data["x"],
    hidden_states_scale=trtllm_data["x_sf"],
    selected_experts=trtllm_data["token_selected_experts"],
    final_scales=trtllm_data["token_final_scales"],
)
tensors = (act_pack, weight_pack)
# --- Eager (heuristic backend) ---
output = moe_layer(tensors, **config, backends=backends)  # optional backends selection
# --- Autotuned eager ---
with autotune(True):
    for tensors in calibration_data:
        output = moe_layer(tensors, **config)
# --- Production layer (amortized, cached) ---
layer = MoELayer(**config)
layer = layer.get_tuned_layer(tensors)  # ensures selection has been done
output = layer(tensors)
# --- Benchmark ---
layer.benchmark(Gemm1Tensors)   # isolate gemm1
layer.benchmark_all()           # full breakdown
# --- Variant via immutable replace ---
fp8_config = dataclasses.replace(
    config, quant=QuantConfig(weight=QuantFormat.FP8PerTensor, activation=QuantFormat.FP8PerTensor)
)
fp8_layer  = MoELayer(**fp8_config)
# --- Repro from issue log ---
repro = MoERepro.from_file("user_issue.log")
repro.run()
repro.benchmark_all()
```

## 3. Config Hierarchy

All configs are frozen dataclasses registered with TVM's object system. The hierarchy:

| Config | Owns |
| --- | --- |
| RoutingConfig | num_experts, top_k, routing method, grouping params, scaling factor |
| QuantConfig | weight / activation / output QuantFormat axes; swizzled_scale_factors, per_token_scale, nvfp4_4over6 (NVFP4 4over6 recipe, §3.4) |
| ExpertConfig | intermediate_size, local sharding params |
| ActivationConfig | common base for typed activation values and their scalar parameters |
| BackendOptions | ordered candidate set via \| operator |
| ExecutionConfig | enable_pdl, tune_max_num_tokens |
| MoEFinalizeConfig | do_finalize, use_fused_finalize |
| MoEConfig | assembles all above; supports \*\*unpacking protocol |

### 3.1 RoutingConfig

```
@tvm.register_object('flashinfer.RoutingConfig')
@dataclass(frozen=True)
class RoutingConfig:
    num_experts:           int
    top_k:                 int
    method:                RoutingMethodType      = RoutingMethodType.Default
    n_group:               Optional[int]          = None
    topk_group:            Optional[int]          = None
    routed_scaling_factor: Optional[float]        = None
```

### 3.2 BackendOptions

Individual backend configs provided in an ordered list. The autotuner or heuristic selects among valid candidates at runtime.

```
# Single backend
backends = [TrtllmFp4Config()]
# Multiple candidates share one MoEActivationPack: for each MMA pair every
# backend consumes the TRT-LLM canonical pack (see MoEActivationPack).
backends = [TrtllmFp4Config(), CuteDslConfig(), CutlassNvfp4Config()]
# | is associative, returns BackendOptions
```

Each backend config declares its own preconditions:

```
class TrtllmFp4Config:
    @classmethod
    def supported(cls, arch: int) -> bool:
        return arch in (100, 103, 107)
class CutlassNvfp4Config:
    @classmethod
    def supported(cls, arch: int) -> bool:
        return arch in (100, 103, 107, 110, 120, 121)
```

### 3.3 MoEConfig — \*\*unpack protocol

MoEConfig implements keys() and __getitem__ so it can be unpacked directly with \*\*. This allows the same config object to be passed to both the eager function and MoELayer.

```
config = MoEConfig(
    routing=RoutingConfig(num_experts=256, top_k=8, method=RoutingMethodType.DeepSeekV3),
    quant=QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4),
    experts=ExpertConfig(intermediate_size=2048, local_num_experts=32),
    backends=[TrtllmFp4Config()],
)
# Unpack into any call accepting these kwargs
output = moe_layer(tensors, **config)
layer  = MoELayer(**config)
# Immutable variant
fp8_config = dataclasses.replace(
    config,
    quant=QuantConfig(
        weight=QuantFormat.FP8PerTensor, activation=QuantFormat.FP8PerTensor
    ),
)
```

### 3.4 QuantConfig.nvfp4_4over6 — the 4over6 recipe

NVFP4 "4over6" is a two-candidate block-scale search inside the quantizer: next to the standard `amax / 6` E4M3 block scale it also tries `amax / 4`, quantizes the block both ways and keeps the one with less reconstruction error. It is a recipe for picking block scales, not a numeric format (the MMA operands stay NVFP4), so it is a knob on `QuantConfig`, not a `QuantFormat`. Before this field it was configured only by the process-wide `FLASHINFER_NVFP4_4OVER6*` variables, which cannot vary per layer or per model.

| `nvfp4_4over6=` | Meaning |
| --- | --- |
| unset (the default) | Read `FLASHINFER_NVFP4_4OVER6*` on every call, byte-for-byte the pre-existing behaviour. A `FutureWarning` is emitted when the environment turns 4over6 on. |
| `None` | 4over6 off. The environment is ignored. |
| `NVFP44Over6Config(...)` | On with exactly this recipe. The environment is ignored, with no per-field merge. |

- **One public type.** The field is `Optional[NVFP44Over6Config]`; "defer to the environment" is the default value (a private `_UNSET` sentinel that callers never spell), not a third public type. Retiring the shim later means flipping the default to `None` with no signature change.
- **One resolution boundary.** `resolve_nvfp4_4over6()` is the only Python code that reads the variables. Below it every kernel driver takes the resolved value under the name `nvfp4_4over6_config`, so an unresolved value cannot reach a `@functools.cache`-d kernel getter unnoticed. The FFI receives a packed `int64`, decoded by `resolveNVFP4Recipe()` in `csrc/nv_internal/tensorrt_llm/kernels/nvfp4Recipe.h`.
- **An explicit setting is never silently ignored.** Support is opt-in per runner via `MoERunner.supports_nvfp4_4over6`; `MoERunner._check_support()` rejects any explicit value (including `None`, which a runner that still reads the environment could not honour) on a runner that has not opted in. `CuteDslRunner` and `TrtllmFp4RoutedRunner` honour a pinned recipe only for NVFP4×NVFP4 with `per_token_scale=True`, the one path where each quantizes the GEMM2 input itself; `CutlassNvfp4Runner` honours it on its standard path, whose activation quantizers have 4over6 variants. `PrimsTsRunner` has no GEMM2-input requantization step (its FC1 epilogue emits NVFP4 on every tactic), so it keeps rejecting explicit values. `MoELayer` names the runners that do support it in its "no usable backend" error.
- **Activations only.** The field governs the runtime activation quantization; weights are quantized by the caller ahead of the call. `QuantConfig.__post_init__` rejects an explicit setting when `activation` is not `QuantFormat.NVFP4`, so the mistake is named where the config is written rather than swallowed by the candidate filter.
- **Flat and unified APIs take the same value.** `nvfp4_quantize(..., nvfp4_4over6=...)`, `make_nvfp4_global_scale(..., nvfp4_4over6_config=...)`, `CuteDslConfig.prepare_weights(..., nvfp4_4over6=...)` and `QuantConfig.nvfp4_4over6` all accept one `NVFP44Over6Config` object.

## 4. Public API

### 4.1 Eager function

Stateless. No autotuning. Backend selected by heuristic priority table. Equivalent to the current flat functions but with structured config.

```
@flashinfer_api
def moe_layer(tensors: MoETensors, *, routing, quant, experts,
              activation=..., backends=..., execution=...) -> Tensor:
    ...
# Usage
output = moe_layer(tensors, **config)
```

### 4.2 MoELayer — stateful, autotuned

Holds workspace and backend selection cache. On first call, selects and caches the best valid backend for the observed tensor shapes and arch. Subsequent calls are zero-overhead dispatch.

```
layer  = MoELayer(**config)
output = layer(tensors)        # first call: selects backend
output = layer(tensors)        # subsequent: cached dispatch
# Component benchmark
layer.benchmark(Gemm1Tensors)  # isolate gemm1 latency
layer.benchmark_all()          # full breakdown by component
```

### 4.3 autotune context manager

Within the with block, every moe_layer call profiles all valid BackendOptions candidates. On exit, the best backend is cached keyed by (device, shape, config hash).

```
with autotune(True):
    for tensors in calibration_data:
        output = moe_layer(tensors, **config)
# After the block, MoELayer uses the measured best
layer = MoELayer(**config)
```

Without the context manager, moe_layer uses the heuristic DEFAULT_PRIORITY table — no profiling overhead, reasonable defaults.

## 5. TVM FFI — Structured Boundary Crossing

The structured config crosses the Python/C++ boundary via TVM's object system. Reflection fires once at the crossing; all downstream C++ access is direct struct member access.

```
// C++ side — mirrors Python dataclass
class RoutingConfigNode : public Object {
 public:
  int num_experts;
  int top_k;
  int method;
  Optional<int> n_group;
  // ...
  static RoutingConfigNode FromObject(ObjectRef obj);  // reflection once
  TVM_DECLARE_FINAL_OBJECT_INFO(RoutingConfigNode, Object);
};
TVM_REGISTER_GLOBAL('flashinfer.moe_layer_fp4')
.set_body_typed([](MoEConfig config, ...) {
    auto routing = RoutingConfigNode::FromObject(config->routing);
    dispatch_fp4(routing.num_experts, routing.top_k, ...);  // native access
});
```

With CUDA graph capture: FFI crossing happens at capture time. Graph replay is pure device-side — zero host overhead on the hot path.

## 6. Repro Tracing

### 6.1 @flashinfer_api decorator

The existing decorator gains one additional responsibility: emit a single-line repro log on every MoE call.

```
logger.debug(
    f'REPRO fn={fn.__name__} '
    f'config={repr(config)} '
    f'shapes={tensor_shapes} '
    f'device={torch.cuda.get_device_name()} '
    f'version={flashinfer.__version__}'
)
```

Because `repr(config)` emits valid Python constructor syntax (all enums use qualified repr), the log line is directly eval-able. No JSON parsing, no schema versioning needed.

### 6.2 MoERepro

Takes a repro log line, reconstructs the config, synthesizes tensors of the correct shape, and reproduces the call.

```
repro = MoERepro.from_file('issue_42.log')
# Reproduce
output = repro.run()
# Component breakdown
repro.benchmark_all()
# RoutingConfig     0.12ms
# Gemm1Config       1.43ms
# ActivationConfig  0.08ms
# Gemm2Config       1.39ms
# FinalizeConfig    0.11ms
# Total             3.13ms
# Isolate backend to narrow regression
repro.isolate_backend(CutlassNvfp4Config())
repro.isolate_backend(TrtllmFp4Config())
```

### 6.3 MoEConfig.from_repr — safe eval

> **Not shipped in the MVP (post-MVP).** This eval-based deserializer belongs to
> the long-range repro design only. The implementation intentionally omits
> `from_repr` — eval-based deserialization is a security smell (review C4-C5/C39)
> and is deferred with the rest of the repro tooling (see "Post-MVP Carryover").
> `repr(config)` still round-trips for logging; only the parser is deferred.

eval() with a restricted namespace. Only config constructors in scope — no arbitrary execution risk.

```
@classmethod
def from_repr(cls, s: str) -> MoEConfig:
    ns = {
        'MoEConfig': cls, 'RoutingConfig': RoutingConfig,
        'RoutingMethodType': RoutingMethodType, ...,
        '__builtins__': {},  # no arbitrary execution
    }
    return eval(s, ns)
```

## 7. File Layout

```
flashinfer/
  moe_layer/
    __init__.py       # public exports
    config.py         # all dataclasses and enums
    layer.py          # MoELayer
    functional.py     # moe_layer eager function
    autotune.py       # autotune context manager
    backends/
      __init__.py     # BACKEND_REGISTRY, DEFAULT_PRIORITY
      trtllm_fp4.py   # TrtllmFp4Config + adapter
      trtllm_fp8.py   # Fp8Block + Fp8PerTensor + adapters
      cutlass.py      # CutlassBf16 / W4A16 / Nvfp4 / Fp8 / Mxfp8 / W4A8 / Humming + adapters
    repro.py          # MoERepro
    tensors.py        # MoETensors, Gemm1Tensors, Gemm2Tensors
```

## 8. Migration Path

The flat functions are not removed. They become internal adapters called only from BACKEND_REGISTRY. Public surface is the new API.

| Phase | Action | User Impact |
| --- | --- | --- |
| 1. Config layer | Add dataclasses + MoEConfig | None — flat API unchanged |
| 2. Adapters | Wrap flat functions in adapters | None — flat API unchanged |
| 3. moe_layer eager | Publish new unified function | Opt-in to new API |
| 4. MoELayer + autotune | Add stateful layer + context manager | Opt-in |
| 5. Repro tracing | Extend @flashinfer_api | Automatic for all users |
| 6. Deprecate flat APIs | Add deprecation warnings | Warning on old call sites |

Each phase is independently valuable and independently shippable.

## 9. Review Comments

These comments were transcribed from the DOCX review metadata. Anchors refer to the text range the comment was attached to in Word.

### C0 — Reviewer 1

**Anchor:** `FlashInfer Unified MoE API`

> Would it be helpful to describe first (1) what FlashInfer should be responsible for and (2) what frameworks should be responsible for, e.g., weight preprocessing (and what FlashInfer provides to support/supplement it)

### C1 — Reviewer 2

**Anchor:** `Design Principles`

> I think one thing we are missing is backend introspection. Frameworks should be able to ask questions like "what are the supported backends for WideEP", "what data-types can I use for my model" etc. to help with their own heuristics. Maybe this doesn't fall under this scope, but it is something we likely need to expose longer-term

### C2 — Reviewer 3

**Anchor:** `Design Principles`

> agree. i'll add it to the doc before resolving. thanks

### C3 — Reviewer 3

**Anchor:** `Design Principles`

> please see "Find possible backends" in "Example Overview" if that workflow sound reasonable

### C4 — Reviewer 4

**Anchor:** `Config is pure data — frozen dataclasses, no behavior, serializable via repr()`

> frozen dataclasses is good. i just have one concern on repr() serialization, its output is not a versioned format, if a constructor signature changes between releases, old repro logs cannot be parseable. Have you considered to_dict() and from_dict() with an explicit schema version field?

### C5 — Reviewer 3

**Anchor:** `Config is pure data — frozen dataclasses, no behavior, serializable via repr()`

> what could go wrong if we don't worry about parsing old repro logs? e.g. limiting the usage to same version repro. as a "repro" the version should align anyway

### C6 — Reviewer 5

**Anchor:** `Frontend owns the schema — backends are consumers`

> A tricky part is scale factor swizzling pattern and the interleaving required by trtllm-gen MoE. Many users aren't clear why these are needed and Flashinfer needs to emphasize these and provide useful tools. For example, MoEConfig can have a method called weight_preprocessing()2 total reactionsReviewer 1 reacted with ➕ at 2026-05-12 20:00 PMReviewer 6 reacted with ➕ at 2026-05-13 01:13 AM

### C7 — Reviewer 3

**Anchor:** `Frontend owns the schema — backends are consumers`

> i missed this detail in the doc. but the plan is to have prepare functions like this https://github.com/flashinfer-ai/flashinfer/pull/3093/changes#diff-0995b259d16c6c37f02b6cc5d8825f9147ddf095a1c9b29846bbdee96ce2ab96R2278-R2280 weight_pack = MoEWeightPack()weight_pack.prepare_for("cute_dsl_nvfp4", cute_dsl_view)weight_pack.prepare_for("trtllm_fp4_routed", trtllm_view)and it's organized into something like a static helper function in TrtllmFp4Config(). (wrapping current standalone functions)

### C8 — Reviewer 7

**Anchor:** `Frontend owns the schema — backends are consumers`

> Could you elaborate on this? I'm not sure I get it.

### C9 — Reviewer 7

**Anchor:** `Immutable by default — use dataclasses.replace() for variants, never mutate`

> Nit: even though I'm all for this, I think it mixes up design and implementation details

### C10 — Reviewer 7

**Anchor:** `# --- Define config once ---`

> Is it fair to summarize the idea of this design as:- User knows the dimensions of their MoE layer- User knows how it is quantized- User knows how routing should happen- User knows batch sizes that they are interested inThis information is mapped to a config type that FlashInfer defines, FlashInfer takes that in and returns something the user can call on their inputs.The `backends` are is just here for optionally overriding the selection? I would almost leave it out of the config type, and pass it as an additional argument.Could we have another function which returns the compatible backends for a config?3 total reactionsReviewer 8 reacted with ➕ at 2026-05-12 16:02 PMReviewer 5 reacted with ➕ at 2026-05-12 16:33 PMReviewer 1 reacted with ➕ at 2026-05-12 20:01 PM

### C11 — Reviewer 3

**Anchor:** `# --- Define config once ---`

> that makes a lot of sense to me! thx for the suggestion

### C12 — Reviewer 3

**Anchor:** `# --- Define config once ---`

> >Could we have another function which returns the compatible backends for a config?that sounds super reasonable too

### C13 — Reviewer 3

**Anchor:** `# --- Define config once ---`

> pls see updated "Example Overview"

### C14 — Reviewer 5

**Anchor:** `quant=QuantConfig(QuantDtype.FP4, QuantGranularity.BlockScale)`

> BTW we also have "MXFP4", so the block size (16 or 32) needs to be exposed

### C15 — Reviewer 8

**Anchor:** `experts=ExpertConfig(intermediate_size=2048, local_num_experts=32),`

> hidden_size as well?

### C16 — Reviewer 8

**Anchor:** `backends=[TrtllmFp4Config(extra_backend_params...), CutlassConfig(extra_backend_params...)]`

> Very often community developers are not aware of which backends are supported for a given routing + quant config. Agree with Reviewer 7 here that there should be an interface where users can query for a list of backends given quant config, hardware architecture. This can also extend to a benchmark option where we give the users an option to also see which backend performs best for a set of shapes of interest.

### C17 — Reviewer 3

**Anchor:** `backends=[TrtllmFp4Config(extra_backend_params...), CutlassConfig(extra_backend_params...)]`

> added a "Find possible backends" step in the example

### C18 — Reviewer 2

**Anchor:** `"unsupported reason..."`

> I wonder if this format would be confusing. I would suggest a `find_backends()` that returns only the valid ones for the config. And then a separate `request_backend(backend_name, config, extra_backend_params)` that returns `Config | Error`

### C19 — Reviewer 2

**Anchor:** `"unsupported reason..."`

> This way if frameworks dont care about customizing backends they can use `find_backends` and just directly use the result. But if the framework is aware of the different backends and wants to customize them it could instead explicitly call request_backend() with the customised parameters

### C20 — Reviewer 1

**Anchor:** `output = layer(tensors)`

> When is the backend decided in this workflow? During the first call of layer(tensors)?

### C21 — Reviewer 3

**Anchor:** `output = layer(tensors)`

> added a line above as a possible solution to make it more explicit and clear

### C22 — Reviewer 1

**Anchor:** `layer.benchmark(Gemm1Tensors) # isolate gemm1`

> Should it be layer's responsibility to do benchmark? I thought it should be something like benchmark(layer, tensors).

### C23 — Reviewer 3

**Anchor:** `layer.benchmark(Gemm1Tensors) # isolate gemm1`

> yeah your suggestion sounds better

### C24 — Reviewer 9

**Anchor:** `routing method`

> Since the interface is being changed, it would be a good chance to rework how the routing method is passed to Flashinfer. I would find it a lot better to not expose the internal enumeration of possible routing methods, but instead receive the routing configuration (scoring function, topK, renorm, topK groups, etc.) and select the correct routing internally. A `supported()` classmethod can be added to allow queries.The drawback of the current enumeration is that it encodes multiple pieces of information. This leads to a large number of methods and to the inference frameworks implementing some version of the above `supported()` function to find out if a model can use Flashinfer MoE, which is error prone and not easily extendable.

### C25 — Reviewer 1

**Anchor:** `routing method`

> @siyuanf@nvidia.com @jiahanc@nvidia.com What do you think?

### C26 — Reviewer 5

**Anchor:** `routing method`

> Having a decoupled routing configuration looks reasonable. However, in the CPP side, we probably need to preserve the enum list to align with Trtllm. Additionally, the user should be able to directly provide the topk_ids, in order to support custom score functions or DeepEP.

### C27 — Reviewer 6

**Anchor:** `routing method`

> @siyuanf@nvidia.com 's point is valid. I agree have a dataclass instead of just enumeration, but we should keep the enumeration in cpp to align with trtllm

### C28 — Reviewer 8

**Anchor:** `dtype (fp4/fp8/bf16),`

> nit: it should reflect both activation and weight dtypes

### C29 — Reviewer 10

**Anchor:** `backends = [TrtllmFp4Config(), TrtllmFp8BlockConfig(), CutlassConfig()]`

> I'm not sure how realistic this is since usually each backend requires different weight processing at model load time or different checkpoints entirely.

### C30 — Reviewer 7

**Anchor:** `backends = [TrtllmFp4Config(), TrtllmFp8BlockConfig(), CutlassConfig()]`

> Agree with Reviewer 10: these backends are different operations with different inputs and potentially different outputs. I'm not sure there's a way of hiding that from the caller.

### C31 — Reviewer 8

**Anchor:** `backends = [TrtllmFp4Config(), TrtllmFp8BlockConfig(), CutlassConfig()]`

> Agree, is the framework still defining and calling weight processing methods like swizzling, shuffling etc?

### C32 — Reviewer 8

**Anchor:** `backends = [TrtllmFp4Config(), TrtllmFp8BlockConfig(), CutlassConfig()]`

> >I'm not sure there's a way of hiding that from the caller.It would be nice to have something like `moe_wrapper.process_weights_after_loading(layer.weight, ... , Backend=<>`1 total reactionReviewer 10 reacted with ➕ at 2026-05-12 19:27 PM

### C33 — Reviewer 3

**Anchor:** `backends = [TrtllmFp4Config(), TrtllmFp8BlockConfig(), CutlassConfig()]`

> sorry it was not meant to be hidden. the doc got a bit old but i sync'd back the idea from the WIP PR. please see "Example Overview"

### C34 — Reviewer 7

**Anchor:** `layer = MoELayer(**config)`

> Do we need to expose layers without implementations? Could we directly pass tensors to the constructor, or have a utility function that returns the "tuned" layer directly? This way no need to track "has this layer been tuned already".

### C35 — Reviewer 3

**Anchor:** `layer = MoELayer(**config)`

> i see your point

### C36 — Reviewer 2

**Anchor:** `layer = MoELayer(**config)`

> Yes I like the idea of an explicit "compile" api. Maybe we could do something similar to CuTe-DSL, though I don't have enough CuTe-DSL experience to know if that is a good design or not (or if it matches how FI/frameworks work)

### C37 — Reviewer 11

**Anchor:** `Config`

> when I instantiate a config, do I have guarantee that it is supported? or is that still "trial and error"?

### C38 — Reviewer 11

**Anchor:** `Config`

> nice I see `find_backend` in the later section

### C39 — Reviewer 4

**Anchor:** `Config is pure data — frozen dataclasses, no behavior, serializable via repr()`

> My concern was mainly like bug reports where the fix lands on a newer version, but agreed that same version repro covers the majority case.

### C40 — Reviewer 2

**Anchor:** `routing method`

> As Reviewer 5 mentioned, an important thing I would consider is ease of supporting custom routing methods. e.g. when DeepSeek released it was a lot of work to bring up the new routing method because it was originally fused. If frameworks are dependent on flashinfer to supply their routing methods this limits their flexibility in enabling new/experimental/research models.I am not sure what the best approach is, since we still want to support all the various fusions, but maybe a "RoutingMethodType.Custom" that accepts a python function would allow users to inject custom scoring functions at the appropriate place, without having to reimplement the routing themselves.Im partial to the API from TRT-LLM where we have a BaseMoeRoutingMethod interface the user can override, but I understand that probably doesnt play well with trtllm backend with its fusions

### C41 — Reviewer 11

**Anchor:** `RoutingConfig`

> does the interface consider routed MoE as well?

### C42 — Reviewer 5

**Anchor:** `method: RoutingMethodType = RoutingMethodType.Default`

> Kindly remind that we now have this file to store enum: flashinfer/tllm_enums.py. It's desirable to put new enums there

## 10. Codex Reviews

Review lens: the current WIP is the MVP for PR #3093, not the full long-range design. The MVP target is NVFP4 only, CuteDSL MoE plus TRTLLM-Gen MoE only, pre-routed inputs only, cross-backend autotuning, CUDA graph tests, and benchmarks.

### MVP Gaps In Current WIP

**CR1 — Config/test API drift.** The current implementation exposes `QuantVariant` and explicit `BackendOptions(candidates=...)`, while `tests/moe/test_moe_api.py` still imports `QuantDtype`, `QuantGranularity`, and `Fp8Variant`, and uses `TrtllmFp4Config() | CutlassConfig()`. This is not a request to widen the MVP; it is a request to make the MVP API and its CPU config tests agree.

**CR2 — Backend preparation is proven but not yet first-class.** `MoEActivationPack` and `MoEWeightPack.prepare_for(...)` give the MVP a clean canonical input shape, but the actual TRTLLM NVFP4 preparation logic still lives in benchmark/test helpers. The MVP goal says per-backend prepare funcs should handle differences, so the shared CuteDSL/TRTLLM NVFP4 prepare entrypoints should move into the implementation surface.

**CR3 — TRTLLM expert offset is not wired through pack input conversion.** `ExpertConfig.local_expert_offset` is stored in config and passed to the TRTLLM kernel, but `TrtllmFp4RoutedRunner.pack_inputs(...)` defaults `local_expert_offset=0`, and `MoELayer` calls it without passing the config offset. For expert-parallel pre-routed inputs, the packed top-k IDs can be wrong when the local shard does not start at expert 0.

**CR4 — Winner caching is single-shape unless the caller rebuilds the layer.** `MoELayer` caches a single `_winner` and `_winner_tactic` after the first call. If the same layer instance is reused for a different token count within `tune_max_num_tokens`, it will not re-run cross-backend selection. The MVP can either make this explicitly one-layer-per-shape/bucket or make the cache shape/bucket-aware.

**CR5 — Token ceiling is only partially threaded into tuning.** `ExecutionConfig.tune_max_num_tokens` gates `MoELayer.__call__`, but the TRTLLM runner's dynamic tuning buckets are still built with an 8192-token ceiling. The MVP benchmark script includes a 16384-token sweep, so the runner tuning config and benchmark expectations need to agree.

**CR6 — MVP scope should fail fast.** The config objects describe more than the MVP can execute, while `MoELayer` silently skips non-MVP backend configs and the current TRTLLM runner hard-codes NVFP4/SwiGLU assumptions internally. For the MVP, unsupported quant variants, activation variants, backend choices, and non-pre-routed call shapes should produce explicit errors.

### Implementation Innovations To Fold Back Into The Doc

**CR7 — Activation and weight packs are sharper than the original `MoETensors` sketch.** The WIP splits per-call activation/routing data (`MoEActivationPack`) from long-lived backend-native weight materializations (`MoEWeightPack`). That directly addresses reviewer concerns about backend-specific preprocessing without pretending all backends share one weight layout.

**CR8 — Cross-backend autotune is a two-stage decision.** Each runner first uses the existing `AutoTuner` to select its best tactic, then `MoELayer` measures each runner at its winning tactic and caches the fastest backend. The original doc says "autotune across backends" but does not spell out this tactic-then-backend selection structure.

**CR9 — Minimal runtime introspection already exists.** `winner_backend` and `reset_winner()` are practical MVP observability hooks. They are smaller than a full backend discovery API but useful for benchmarks, debugging, and validating winner selection.

**CR10 — The WIP tests are more concrete than the design doc.** `tests/moe/test_unified_moe_api.py` checks the selected `MoELayer` output against a shared BF16 reference, checks each candidate backend against the same reference, verifies autotune visits all candidates, and checks CUDA graph replay against eager output.

**CR11 — The benchmark path reports candidates, not only the selected layer.** `unified_nvfp4_moe` builds both backend-native weight views on one `MoEWeightPack`, triggers winner selection, then emits one result row per candidate backend with winner metadata. That is useful MVP evidence and should be reflected in the doc.

## 11. Task Tracking

This tracker is scoped to the PR #3093 MVP, not the full long-range API design. Its purpose is continuity: what already landed in the current branch, what still needs tightening before review, and what should stay out of scope.

> **Status (2026-05-31): MVP scope complete.** Every "Today's MVP Cut" item and every "Remaining MVP Follow-Up" (CR1–CR11) is done and validated on a B200 (SM100): the unified-MoE GPU tests **9/9** (layer + per-backend accuracy vs bf16, autotune visits both candidates, CUDA-graph replay), the CPU config tests **97/97** (CPU config + fail-fast validation), and the `unified_nvfp4_moe` benchmark sweep (128→16384 tokens) with `--refcheck` passing for both backends. Only **Post-MVP Carryover** and **Explicit Non-Goals** remain open by design.

> **Status (2026-06-01): PR #3093 review-comment pass.** Addressed the open GitHub review threads without widening MVP scope. Bot threads: the redundant `pack_inputs(local_expert_offset=...)` was already fixed (reads from config — CR3); removed the eval-based `MoEConfig.from_repr` (eval is a security smell and repro/serialization is documented Post-MVP — see C4-C5/C39); broke the import-time `layer.py → testing.utils` coupling by lazy-importing `bench_gpu_time` on the autotune path only. Human threads (benchmark merge damage): `benchmarks/routines/moe.py` was reconciled against `main` so its diff is now **purely additive** (the `unified_nvfp4_moe` routine) — the accidentally-dropped `bgmv_moe` routine, `warn_if_pdl_unsupported`, and all `enable_pdl=args.enable_pdl` call-sites are restored; the `unified_nvfp4_moe` arch table was trimmed to the SM100 entries it actually supports (`10.0`/`10.3`); the sweep script moved to `benchmarks/bench_unified_moe.sh`; and the two MoE test files were merged + renamed to `tests/moe/test_unified_moe.py` (96 CPU config tests after dropping the `from_repr` round-trip + 9 SM100 GPU tests). Re-validated on B200: benchmark/library imports clean, **96 CPU config tests pass**, full file collects 105 tests. (Nightly/dashboard tracking of the sweep script is left as a separate CI-infra follow-up.)

### Release Gates (do before this ships in a tagged release)

The branch can merge to `main` early for team review and may land in a nightly/early release. To avoid implying any stability/observability commitment on a still-evolving API surface, the MVP **intentionally shipped the new unified MoE APIs without the `@flashinfer_api` decorator** (no logging / repro-trace / stability contract). That was deliberate — not an oversight — and reserved the right to change `MoEConfig` / `MoELayer` / `MoEActivationPack` / `MoEWeightPack` / the runners / `prepare_weights` freely pre-release.

**Status (v0.7.0 release cut): the logging half of the gate is closed.** `MoELayer.__init__`
and `MoELayer.__call__` now carry `@flashinfer_api`, which makes the unified MoE API an
official, observable FlashInfer entry point. `"MoELayer"` was added to the class-name
prefix list in `flashinfer/api_logging.py` so calls log as `MoELayer.__call__` rather than
a bare `__call__`, and so the name is usable as a `FLASHINFER_DUMP_INCLUDE` /
`FLASHINFER_DUMP_EXCLUDE` pattern.

Both remaining gates below are blocked on the same root cause, and it is not an MoE
problem: the API-observability infrastructure addresses arguments as *flat parameters*.
`flashinfer/trace/template.py::_get_tensor` resolves a tensor with `kwargs.get(param)`
plus an optional tuple index, and `api_logging.py::_extract_value_for_dump` recurses only
through `list` / `tuple` / `dict`. The unified MoE API deliberately groups its tensors
into two lifetime-scoped dataclasses (`MoEActivationPack`, `MoEWeightPack` — see the
rationale above this section), so neither mechanism can see inside them.

| Status | Gate | Notes |
| --- | --- | --- |
| [x] | Add `@flashinfer_api` to the public unified MoE execution entry points **at release time**, not before. | Done on `MoELayer.__init__` and `MoELayer.__call__`. `__init__` is decorated so the config is logged crash-safely *before* backend discovery and `runner.build()` (JIT compile) run — the two places construction actually fails. The runners' `pack_inputs` / `forward` are deliberately **not** decorated: they are `TunableRunner` plumbing driven by the autotuner in a tight per-tactic loop, and `MoELayer.__call__` already logs the same tensors one level up. The frozen `*Config` dataclasses and their `supported()` / `prepare_weights()` / `prepare_activations()` classmethods are **not** decorated either — see the per-entry-point rationale in the PR description. |
| [ ] | Make level-10 (`FLASHINFER_LOGLEVEL=10`) dumps of `MoELayer.__call__` contain the actual input tensors. | **Partial today.** `_extract_value_for_dump` walks `list` / `tuple` / `dict` but falls through to `_serialize_value` for any other object, so a pack is recorded as `{"type": "MoEActivationPack", "repr": ...}` metadata and its tensors never reach `inputs.pt`. Levels 1/3/5 are unaffected (shape/dtype/device/stats all come from the pack repr and the output tensor). Fixing this means teaching `_extract_value_for_dump` to recurse into dataclasses — a change to the shared walker that alters dump contents for *every* decorated API, so it is out of scope for an rc cut. |
| [ ] | Add a `TraceTemplate` for `MoELayer.__call__` per the `AGENTS.md` "Trace Template Checklist". | **Blocked on trace infrastructure, not on MoE.** No attribute traversal exists in `_get_tensor` / `Tensor(param=...)`, and the routing/quant shape axes live on `self.config` rather than in the signature, so no template can reach a single tensor or axis today (`flashinfer/trace/` contains zero references to `MoELayer` / the packs). Closing this gate requires either dotted-path parameter support or a pack-flattening adapter; both are trace-framework changes and belong in their own PR. Until then `MoELayer` gets the logging half of `@flashinfer_api` but no `fi_trace`. Bare `@flashinfer_api` with no `trace=` is established house style for exactly this case (e.g. `flashinfer/norm/__init__.py:392`, `flashinfer/fused_moe/core.py:5409`). |

To keep the decorator from being actively harmful while those gates are open,
`MoEActivationPack` and `MoEWeightPack` now define metadata-only `__repr__`s
(`flashinfer/fused_moe/api.py`). Without them the inherited dataclass `__repr__` calls
`repr()` on every tensor field, and `api_logging.py` reaches that repr on the level-3+
logging path *and* the level-10 metadata path. `_serialize_value` documents the hazard in
its own source — "Do not call str()/repr() on containers that may hold CUDA tensors.
Tensor repr can read device data and invalidate CUDA graph capture." — but its guard is
keyed on the concrete container types and a dataclass slips past it.

### Landed In Current Branch

| Status | Task | Continuity notes |
| --- | --- | --- |
| [x] | Add the MVP config and pack surface. | `MoEConfig`, component configs, `MoEActivationPack`, and `MoEWeightPack` exist in `flashinfer/fused_moe/api.py`. |
| [x] | Add two MVP backend runners. | `CuteDslRunner` and `TrtllmFp4RoutedRunner` exist as `TunableRunner` adapters in `flashinfer/fused_moe/runners.py`. |
| [x] | Add cross-backend `MoELayer` dispatch. | `MoELayer` builds compatible runners, selects a winner, caches it, and exposes `winner_backend` plus `reset_winner()`. |
| [x] | Preserve legacy flat MoE APIs. | `flashinfer/fused_moe/__init__.py` exports the new MVP API while keeping the existing flat APIs available. |
| [x] | Add unified NVFP4 benchmark path. | `unified_nvfp4_moe` is wired into the benchmark registry; the sweep script is `benchmarks/bench_unified_moe.sh`. |
| [x] | Add MVP accuracy, autotune, and CUDA graph tests. | `tests/moe/test_unified_moe.py` covers CPU config tests plus shared-reference accuracy, candidate visitation, and graph replay. |

### MVP As-Built Reference

The aspirational API in §2–§4 (eager `moe_layer(...)`, `MoETensors`, `find_backends`, pipe-operator backends) describes the long-range design. What actually shipped for the PR #3093 MVP is narrower and pack-based; this section is the authoritative end-to-end description of the as-built surface (CR7–CR9).

```python
import torch
from flashinfer.fused_moe import (
    MoEConfig, RoutingConfig, QuantConfig, QuantFormat, ExpertConfig,
    SwiGLU, ExecutionConfig, MoELayer,
    MoEActivationPack, MoEWeightPack, CuteDslConfig, TrtllmFp4Config,
)
from flashinfer.fused_moe.api import BackendOptions
from flashinfer.autotuner import autotune

# 1. Config — three-axis QuantFormat; explicit candidate set.
config = MoEConfig(
    routing=RoutingConfig(num_experts=32, top_k=2),
    quant=QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4),
    experts=ExpertConfig(intermediate_size=512, local_num_experts=32),
    activation=SwiGLU(alpha=1.0, beta=0.0),              # typed + hashable
    backend=BackendOptions(candidates=(CuteDslConfig(), TrtllmFp4Config())),
    execution=ExecutionConfig(tune_max_num_tokens=8192),
)

# 2. Long-lived weights: one MoEWeightPack holds a backend-native view per
#    backend, built from canonical bf16 weights by first-class prepare helpers.
weights = MoEWeightPack()
weights.prepare_for("cute_dsl_nvfp4",
    CuteDslConfig.prepare_weights(w1_bf16, w2_bf16, num_local_experts=32,
                                  hidden_size=1024, intermediate_size=512))
weights.prepare_for("trtllm_fp4_routed",
    TrtllmFp4Config.prepare_weights(w1_bf16, w2_bf16, num_local_experts=32,
                                    hidden_size=1024, intermediate_size=512))

# 3. Per-call activations: pre-routed (topk_ids/topk_weights supplied).
act = MoEActivationPack(
    hidden_states_q=x_q,             # [M, H//2] uint8 packed NVFP4
    hidden_states_scale=x_sf,        # [M, H//16] float8_e4m3fn (or uint8 bytes)
    topk_ids=topk_ids,               # [M, top_k] int32
    topk_weights=topk_weights,       # [M, top_k] float32
)

# 4. Dispatch. First call per token-bucket runs cross-backend selection.
layer = MoELayer(config)
with autotune(True):
    out = layer(act, weights)        # tunes + selects winner for this bucket
print(layer.winner_backend)          # e.g. "cute_dsl_nvfp4"
out = layer(act, weights)            # subsequent calls: cached winner dispatch
```

Key mechanisms (and where they live):

- **Two packs, two lifetimes.** `MoEWeightPack` holds long-lived, backend-native weight materializations keyed by `backend_key` (`prepare_for` / `get_view`); `MoEActivationPack` carries per-call pre-routed activations. This is the concrete answer to reviewers' "backends need different weight preprocessing" concern (C29–C32): each backend stores its own view, none is hidden from the caller.
- **One activation pack per MMA pair.** For NVFP4×NVFP4, MXFP4×MXFP8, MXFP8×MXFP8 and per-tensor FP8 every backend consumes the TRT-LLM canonical `hidden_states_q` / `hidden_states_scale` (formats per pair: `MoEActivationPack` docstring), so a mixed candidate set such as `(TrtllmFp4Config(), CuteDslConfig(), CutlassNvfp4Config())` runs on one pack and the `prepare_activations` helpers of different backends for one pair are interchangeable. Per-tensor FP8 carries no pack scale: the static `hidden_states_scale_global` / `intermediate_scale_global` are `prepare_weights` inputs of both `TrtllmFp8PerTensorConfig` and `CutlassFp8PerTensorConfig`, and CUTLASS folds its flat `quant_scales` from them at load time. Exceptions: b12x / cuTile NVFP4 take BF16 and quantize in-kernel, so they do not share candidate sets with the pre-quantized NVFP4 backends; the opt-in `QuantConfig(swizzled_scale_factors=True)` selects the flat swizzled MXFP8 `input_sf` that only the CUTLASS MXFP8 runners consume (every other runner rejects the flag in `check_support`); `QuantConfig(per_token_scale=True)` is accepted only by runners with `supports_per_token_scale` (TRT-LLM FP4, CuteDSL, Prims-TS, all NVFP4×NVFP4 only), and a non-None `MoEActivationPack.per_token_scale` only when that flag is set on the config, since the TRT-LLM and Prims-TS launchers switch kernels on the tensor's presence; every other combination is rejected in `check_support` / `MoERunner._validate_pack_contract` rather than dropping or silently honoring the scale. Routing is matched separately: `routing_input_mode` support is per runner (`supported_routing_modes`); `MoELayer.__call__` filters on it and every `pack_inputs` re-checks it through `MoERunner._validate_pack_contract`.
- **First-class prep.** `TrtllmFp4Config.prepare_weights(...)` / `CuteDslConfig.prepare_weights(...)` / `CutlassNvfp4Config.prepare_weights(...)` (and the other quant-specific `Cutlass*Config.prepare_weights` helpers, backed by `flashinfer/fused_moe/prepare.py`) turn canonical bf16 weights into the native views (C6/C7). Weight views are backend-native: CUTLASS NVFP4 uses swizzled `fp4_quantize` scales, not the TRTLLM shuffle / BlockMajorK path, and CUTLASS FP8 / MXFP8 / W4A8 / Humming likewise keep unshuffled or mixed-input layouts distinct from TRTLLM. The quantized activation payload is shared: for NVFP4×NVFP4, MXFP4×MXFP8, MXFP8×MXFP8 and per-tensor FP8 every backend consumes the TRT-LLM canonical `hidden_states_q` / `hidden_states_scale`, so the `prepare_activations` helpers of different backends for one pair are interchangeable (see "One activation pack per MMA pair" below). Each quant mode uses its matching `Cutlass*Config` / `Cutlass*Runner`; there is no quant-neutral CUTLASS fallback.
- **One canonical source order.** Every `prepare_weights` takes gated `w1` as `[E, 2I, H]` with rows `[up, gate]` (first `I` rows are the linear half, last `I` the gate); backends that need `[gate, up]` swap halves in their prepare helper, never in `MoEConfig`. A caller holding `[gate, up]` checkpoints does one `chunk`/`cat` at load. The fuzz references read this order for every backend; `tests/moe/test_unified_moe.py::test_bf16_gate_up_row_order_is_up_then_gate` additionally runs asymmetric halves through the TRT-LLM and CUTLASS BF16 runners so a kernel and reference that share a swap cannot both pass.
- **Breaking change — `CutlassConfig` removed.** The deprecated, unregistered `CutlassConfig` placeholder is gone. It was never a runnable `MoELayer` backend (`supported()` always returned false; it was not in `_BACKEND_RUNNERS`). Import, annotate, serialize, or feature-detect a quant-specific type instead (`CutlassBf16Config`, `CutlassNvfp4Config`, `CutlassFp8PerTensorConfig`, `CutlassFp8BlockConfig`, `CutlassMxfp8Config`, `CutlassMxfp8Mxfp4Config`, `CutlassW4A16Config`, `CutlassW4A8Config`, `CutlassHummingConfig`). Historical **Anchor:** / CR1 quotes earlier in this document still mention `CutlassConfig` as review history, not current API.
- **Two-stage cross-backend autotune** (`MoELayer._select_winner`, runners' delegation): for each candidate, the `AutoTuner.choose_one` picks the best *within-backend tactic* (each backend tuned in its own native input schema), then `bench_gpu_time` compares the candidates at their winning tactics and the fastest backend is dispatched. This comparison captures `pack_inputs` plus `forward`, including per-call GPU conversions and routing-ID packing. One-time preparation runs before capture; Python overhead is excluded from graph replay timing. A single `choose_one` over both runners is not possible because their input schemas differ — hence the explicit two stages.
- **Winner caching is per token-bucket** (`map_to_hybrid_bucket`): reusing one `MoELayer` across token counts re-selects per bucket; `winner_backend` reports the most-recent choice and `reset_winner()` clears the cache.
- **Untimed selections.** A backend whose runner sets `prefer_when_accepted` (meant for a backend whose acceptance envelope is exactly where it measured faster than the other backends, such as one of kernels specialized for a single served configuration; no stock backend sets it) wins every bucket it accepts without cross-backend timing, outside `flashinfer.autotune(True)`. Under `autotune(True)` all eligible backends are timed, and a bucket whose winner was taken untimed is selected again. Nothing is timed, tuned or precompiled inside a CUDA-graph capture, also under `autotune(True)`, since each synchronizes the device: a cached winner is replayed, and a first call of a bucket takes the first eligible candidate in configured order (leaving out runners that set `capture_requires_eager_selection`), with the tactic the autotuner already has for it (else the fallback tactic), and caches it as untimed, so the next call of the bucket outside a capture selects again. A capture-time selection of one candidate is also selected again on its next eager call, which tunes it and precompiles its bucket. Capture is checked on the layer's device, not only on the current one.
- **Fail-fast scope:** each runner declares MMA ``(weight, activation)`` pairs
  plus ``supported_output_formats``; ``QuantConfig`` only checks that each axis
  is a ``QuantFormat``. Unsupported combinations are filtered before build, the
  empty-candidate ``MoELayer`` error names ``weight=`` / ``activation=`` /
  ``output=``, and direct-runner calls raise a specific ``NotImplementedError``.
- **Runners delegate** to canonical inner runners (`CuteDslFusedMoERunner` / `core.MoERunner`); the unified adapters only translate Packs ⇄ the inner runner's native tensor list.
- **Direct-runner packed-call lifetime.** Preserve the exact object returned by
  `runner.pack_inputs(...)` until `runner.forward(...)`; TRTLLM runners attach
  immutable per-call launch state and a matching tuning config to that list
  subclass. Direct forward recovers the metadata from the packed object:

  ```python
  inputs = runner.pack_inputs(act, weights)
  out = runner.forward(inputs, tactic=-1)
  ```

  Do not replace `inputs` with `list(inputs)` or a slice. Callers that invoke
  the autotuner directly must carry the metadata explicitly because profiling
  synthesizes ordinary tensor lists:

  ```python
  _, tactic = tuner.choose_one(
      custom_op=f"moe_{runner.backend_key}",
      runners=[runner],
      tuning_config=runner.tuning_config_for(inputs),
      inputs=inputs,
      **runner.launch_kwargs_for(inputs),
  )
  out = runner.forward(inputs, tactic=tactic)
  ```

### Typed activation values and backend parity

The unreleased enum-wrapper/singleton spelling was replaced by frozen values:
`SwiGLU(alpha, beta, limit)`, `SiTU(gate_scale, linear_scale, clamp_limit)`,
`GeGLU()`, `ReLU2()`, `GeGLUTanh()`, `SwiGLUStep(limit)`, `PowLU(m, limit)`,
`Identity()`, `GELU()`, `ReLU()`, and `SiLU()`.
Every value exposes `.type` and `.is_gated`; scalar fields participate in
equality, hashing, repr serialization, and tactic-cache identity. Per-expert
controls remain in backend-native `MoEWeightPack` views: TRT-LLM uses
`gemm1_alpha` / `gemm1_beta` / `gemm1_clamp_limit`, while CUTLASS SiTU uses
`situ_beta` / `situ_linear_beta`. Where supported, these tensors override the
config-derived values.

TRT-LLM supports StepFun's clipped activation through `SwiGLUStep(limit=7)`:

```python
activation = SwiGLUStep(limit=7.0)
# Physical values, after FC1 dequantization:
activated = up.clamp(-7.0, 7.0) * torch.nn.functional.silu(gate).clamp(max=7.0)
```

The gate is capped after SiLU. The fused epilogue accepts a per-expert
`gemm1_clamp_limit` tensor and rejects `gemm1_alpha` / `gemm1_beta` for this
activation. A null limit pointer uses physical `7`; a custom typed limit,
including `SwiGLUStep(limit=16)`, is materialized during weight preparation.
An explicit tensor in the prepared view overrides that typed limit.

The tensor contains raw FC1 accumulator limits: for NVFP4 and per-tensor FP8,
divide physical limits by the FC1 gate dequantization scale. BF16 and MXFP8
use physical limits directly. The FP8 preparation helper performs this
conversion, and the NVFP4 helper prepares unit global scales. With fused
shared experts in NVFP4 or MXFP8, append the shared expert limits after the
routed expert limits:

```python
limits = torch.full((num_local_experts + 1,), 7.0, device=device)
limits[-1] = 16.0
gate_scale = view.get(
    "output1_scales_gate_scalar", view.get("output1_scale_gate_scalar")
)
view["gemm1_clamp_limit"] = (
    limits if gate_scale is None else limits / gate_scale
).contiguous()
```

The fused StepFun epilogue supports BF16, FP8 per tensor, MXFP8 block scale,
and NVFP4. DeepSeek FP8 uses a separate activation kernel and rejects StepFun.
NVFP4 also supports explicit per-token scaling through BF16-output FC1
StepFun cubins followed by per-token requantization for FC2.
The TRT-LLM backend requires batched-GEMM export `7.0.5.0.4.0` or later
containing StepFun epilogues; older artifacts report missing StepFun kernels.

StepFun trace references consume the same native weight layouts as the APIs:
BF16 uses BlockMajorK, and shuffled weights use the prepared FC1/FC2 row
order. MXFP8 and NVFP4 additionally use 128x4 weight-scale layouts. BF16 and
MXFP8 traces retain `use_shuffled_weight` to select the row order. Serialized
references restore these layouts using PyTorch.

For CUTLASS, per-expert `PowLU` overrides use the generic slots with changed meaning:
`gemm1_alpha` carries the exponent `m` (not a sigmoid slope) and
`gemm1_clamp_limit` the post-activation clamp on the gate plus the symmetric
clamp on the linear branch; `gemm1_beta` has no PowLU meaning and per-expert
overrides naming it are rejected.

`SiTU.linear_scale` is the linear-branch soft-clamp scale, applied as
`linear_scale * tanh(linear / linear_scale)`. It accepts `None` for the
unclamped linear branch, which only the CuTe-DSL scalar ABI can express: the
TRT-LLM path carries the value in a per-expert `gemm1_beta` float tensor that
has no encoding for "no clamp", so TRT-LLM runners reject `None` rather than
silently dropping the parameter.

### Cake StepFun backend (`cake_stepfun`)

`CakeStepFunConfig(backend="cake_stepfun")` is an opt-in Blackwell (exact SM100 /
SM103) backend for the StepFun fused MoE: `SwiGLUStep(limit)` with a per-expert
`gemm1_clamp_limit`, over `BF16×BF16`, `FP8PerTensor×FP8PerTensor`, `MXFP8×MXFP8`
and `NVFP4×NVFP4` (also with `per_token_scale`). Every stage of the forward --
routing (`Renormalize`), FC1 with the StepFun epilogue, the NVFP4 per-token
requantization, FC2 and finalize -- is an exported Cake kernel of the cake-build/1
package `flashinfer.experimental.cake_stepfun_moe` (`build.json` + the shared
`cake_build.py` loader + a TVM-FFI binding per kernel, shared where only its
compile definitions differ); the stage sequence,
the launch grids, the buffer set and the tile choice are the package's Python
`cake_backend.py`, and `flashinfer.fused_moe` keeps a thin facade
(`CakeStepFunConfig`, `CakeStepFunRunner` and its four family runners). It is not
in the default backend list; weights must come from
`CakeStepFunConfig.prepare_weights` (view `cake_stepfun`). A tactic is the FC1 /
FC2 tile, enumerated over the tiles the package exports for the family and the
shape (`tactic=-1` selects the planner's centre tile). Routing reads logits
(`RoutingInputMode.FromLogits`) or unpacked pre-computed top-k ids + bf16 / fp32
weights (`RoutingInputMode.UnpackedPrecomputed`); fused shared experts, LoRA
deltas and routing biases are rejected. `FLASHINFER_CAKE_STEPFUN_FULL_PATH` is read
only by the `flashinfer.fused_moe` entry (`auto` / `1`); the FC1-only hybrid of
#6046 was removed by the cake-build/1 migration, so `0` raises
`NotImplementedError`. The host contract lives in
`flashinfer/experimental/cake_stepfun_moe/README.md`.

The class-level matrix below is generated from the registered runner classes.
The Quantization column is always the MMA pair ``weight×activation``
(``NVFP4×NVFP4``, not ``NVFP4``). The two W4A16 encodings appear as
``MXFP4×BF16`` (TRTLLM / CUTLASS SM90) and ``NVFP4×BF16`` (CuTe-DSL / b12x).
Regenerate its contents with:

```bash
python scripts/generate_moe_activation_matrix.py --write
```

<!-- BEGIN GENERATED MOE ACTIVATION MATRIX -->
| Backend | Config | Quantization | Typed activations |
| --- | --- | --- | --- |
| `b12x_nvfp4` | `B12xNvfp4Config` | `NVFP4×NVFP4` | `SwiGLU`, `GeGLUTanh`, `ReLU2` |
| `b12x_w4a16` | `B12xW4A16Config` | `NVFP4×BF16` | `SwiGLU`, `ReLU2` |
| `batch_invariant_bf16` | `BatchInvariantBf16Config` | `BF16×BF16` | `SwiGLU`, `SwiGLUStep`, `GeGLU`, `GeGLUTanh`, `SiTU`, `PowLU`, `ReLU2`, `Identity`, `GELU`, `ReLU`, `SiLU` |
| `batch_invariant_fp4` | `BatchInvariantFp4Config` | `MXFP4×MXFP4` | `SwiGLU`, `SwiGLUStep`, `GeGLU`, `GeGLUTanh`, `SiTU`, `PowLU`, `ReLU2`, `Identity`, `GELU`, `ReLU`, `SiLU` |
| `batch_invariant_fp4` | `BatchInvariantFp4Config` | `MXFP4×MXFP8` | `SwiGLU`, `SwiGLUStep`, `GeGLU`, `GeGLUTanh`, `SiTU`, `PowLU`, `ReLU2`, `Identity`, `GELU`, `ReLU`, `SiLU` |
| `batch_invariant_fp4` | `BatchInvariantFp4Config` | `NVFP4×NVFP4` | `SwiGLU`, `SwiGLUStep`, `GeGLU`, `GeGLUTanh`, `SiTU`, `PowLU`, `ReLU2`, `Identity`, `GELU`, `ReLU`, `SiLU` |
| `batch_invariant_fp8_block` | `BatchInvariantFp8BlockConfig` | `DeepSeekFp8×DeepSeekFp8` | `SwiGLU`, `SwiGLUStep`, `GeGLU`, `GeGLUTanh`, `SiTU`, `PowLU`, `ReLU2`, `Identity`, `GELU`, `ReLU`, `SiLU` |
| `batch_invariant_fp8_block` | `BatchInvariantFp8BlockConfig` | `MXFP8×MXFP8` | `SwiGLU`, `SwiGLUStep`, `GeGLU`, `GeGLUTanh`, `SiTU`, `PowLU`, `ReLU2`, `Identity`, `GELU`, `ReLU`, `SiLU` |
| `batch_invariant_fp8_per_tensor` | `BatchInvariantFp8PerTensorConfig` | `FP8PerTensor×FP8PerTensor` | `SwiGLU`, `SwiGLUStep`, `GeGLU`, `GeGLUTanh`, `SiTU`, `PowLU`, `ReLU2`, `Identity`, `GELU`, `ReLU`, `SiLU` |
| `cake` | `CakeWarpDecodeConfig` | `NVFP4×NVFP4` | `SwiGLU`, `SiLU`, `SiTU` |
| `cake_stepfun` | `CakeStepFunConfig` | `BF16×BF16` | `SwiGLUStep` |
| `cake_stepfun` | `CakeStepFunConfig` | `FP8PerTensor×FP8PerTensor` | `SwiGLUStep` |
| `cake_stepfun` | `CakeStepFunConfig` | `MXFP8×MXFP8` | `SwiGLUStep` |
| `cake_stepfun` | `CakeStepFunConfig` | `NVFP4×NVFP4` | `SwiGLUStep` |
| `colonels_bf16` | `ColonelsBf16Config` | `BF16×BF16` | `SwiGLU`, `ReLU2`, `ClampedReLU2` |
| `colonels_fp8_block` | `ColonelsFp8BlockConfig` | `DeepSeekFp8×DeepSeekFp8` | `SwiGLU` |
| `cudnn_frost_bf16` | `CudnnFrostBf16Config` | `BF16×BF16` | `SwiGLU`, `GeGLU`, `GeGLUTanh`, `ReLU2`, `SiTU`, `SwiGLUStep`, `GELU`, `ReLU`, `SiLU`, `Identity` |
| `cudnn_frost_mxfp8` | `CudnnFrostMxfp8Config` | `MXFP8×MXFP8` | `SwiGLU`, `GeGLU`, `GeGLUTanh`, `ReLU2`, `SiTU`, `SwiGLUStep`, `GELU`, `ReLU`, `SiLU`, `Identity` |
| `cudnn_frost_mxfp8_mxfp4` | `CudnnFrostMxfp8Mxfp4Config` | `MXFP4×MXFP8` | `SwiGLU`, `GeGLU`, `GeGLUTanh`, `ReLU2`, `SiTU`, `SwiGLUStep`, `GELU`, `ReLU`, `SiLU`, `Identity` |
| `cudnn_frost_nvfp4` | `CudnnFrostNvfp4Config` | `NVFP4×NVFP4` | `SwiGLU`, `GeGLU`, `GeGLUTanh`, `ReLU2`, `SiTU`, `SwiGLUStep`, `GELU`, `ReLU`, `SiLU`, `Identity` |
| `cudnn_grouped_gemm_bf16` | `CudnnGroupedGemmBf16Config` | `BF16×BF16` | `SwiGLU`, `GeGLU`, `GELU`, `ReLU`, `SiLU`, `Identity` |
| `cudnn_grouped_gemm_fp8_per_tensor` | `CudnnGroupedGemmFp8PerTensorConfig` | `FP8PerTensor×FP8PerTensor` | `SwiGLU`, `GeGLU`, `GELU`, `ReLU`, `SiLU`, `Identity` |
| `cudnn_grouped_gemm_mxfp8` | `CudnnGroupedGemmMxfp8Config` | `MXFP8×MXFP8` | `SwiGLU`, `GeGLU`, `GELU`, `ReLU`, `SiLU`, `Identity` |
| `cudnn_grouped_gemm_nvfp4` | `CudnnGroupedGemmNvfp4Config` | `NVFP4×NVFP4` | `SwiGLU`, `GeGLU`, `GELU`, `ReLU`, `SiLU`, `Identity` |
| `cute_dsl` | `CuteDslConfig` | `MXFP4×MXFP8` | `SwiGLU`, `GeGLUTanh`, `ReLU2`, `SiTU` |
| `cute_dsl` | `CuteDslConfig` | `MXFP8×MXFP8` | `SwiGLU`, `GeGLUTanh`, `ReLU2`, `SiTU` |
| `cute_dsl` | `CuteDslConfig` | `NVFP4×BF16` | `SwiGLU`, `GeGLUTanh`, `ReLU2`, `SiTU` |
| `cute_dsl` | `CuteDslConfig` | `NVFP4×NVFP4` | `SwiGLU`, `GeGLUTanh`, `ReLU2`, `SiTU` |
| `cutile_bf16` | `CuTileBf16Config` | `BF16×BF16` | `SwiGLU`, `SwiGLUStep`, `GeGLU`, `GeGLUTanh`, `ReLU2`, `SiTU`, `Identity`, `GELU`, `ReLU`, `SiLU` |
| `cutile_fp8_per_tensor` | `CuTileFp8PerTensorBf16Config` | `FP8PerTensor×BF16` | `SwiGLU`, `SwiGLUStep`, `GeGLU`, `GeGLUTanh`, `ReLU2`, `SiTU`, `Identity`, `GELU`, `ReLU`, `SiLU` |
| `cutile_fp8_per_tensor` | `CuTileFp8PerTensorConfig` | `FP8PerTensor×FP8PerTensor` | `SwiGLU`, `SwiGLUStep`, `GeGLU`, `GeGLUTanh`, `ReLU2`, `SiTU`, `Identity`, `GELU`, `ReLU`, `SiLU` |
| `cutile_mxfp4` | `CuTileMxfp4Bf16Config` | `MXFP4×BF16` | `SwiGLU`, `SwiGLUStep`, `GeGLU`, `GeGLUTanh`, `ReLU2`, `SiTU`, `Identity`, `GELU`, `ReLU`, `SiLU` |
| `cutile_mxfp4` | `CuTileMxfp4Config` | `MXFP4×MXFP4` | `SwiGLU`, `SwiGLUStep`, `GeGLU`, `GeGLUTanh`, `ReLU2`, `SiTU`, `Identity`, `GELU`, `ReLU`, `SiLU` |
| `cutile_mxfp4` | `CuTileMxfp4Mxfp8Config` | `MXFP4×MXFP8` | `SwiGLU`, `SwiGLUStep`, `GeGLU`, `GeGLUTanh`, `ReLU2`, `SiTU`, `Identity`, `GELU`, `ReLU`, `SiLU` |
| `cutile_mxfp8` | `CuTileMxfp8Bf16Config` | `MXFP8×BF16` | `SwiGLU`, `SwiGLUStep`, `GeGLU`, `GeGLUTanh`, `ReLU2`, `SiTU`, `Identity`, `GELU`, `ReLU`, `SiLU` |
| `cutile_mxfp8` | `CuTileMxfp8Config` | `MXFP8×MXFP8` | `SwiGLU`, `SwiGLUStep`, `GeGLU`, `GeGLUTanh`, `ReLU2`, `SiTU`, `Identity`, `GELU`, `ReLU`, `SiLU` |
| `cutile_nvfp4` | `CuTileNvfp4Bf16Config` | `NVFP4×BF16` | `SwiGLU`, `SwiGLUStep`, `GeGLU`, `GeGLUTanh`, `ReLU2`, `SiTU`, `Identity`, `GELU`, `ReLU`, `SiLU` |
| `cutile_nvfp4` | `CuTileNvfp4Config` | `NVFP4×NVFP4` | `SwiGLU`, `SwiGLUStep`, `GeGLU`, `GeGLUTanh`, `ReLU2`, `SiTU`, `Identity`, `GELU`, `ReLU`, `SiLU` |
| `cutlass_bf16` | `CutlassBf16Config` | `BF16×BF16` | `SwiGLU`, `SwiGLUStep`, `GeGLU`, `GeGLUTanh`, `ReLU2`, `SiTU`, `PowLU`, `Identity`, `GELU`, `ReLU`, `SiLU` |
| `cutlass_fp8_block` | `CutlassFp8BlockConfig` | `DeepSeekFp8×DeepSeekFp8` | `SwiGLU`, `SwiGLUStep`, `GeGLU`, `GeGLUTanh`, `ReLU2`, `SiTU`, `PowLU`, `Identity`, `GELU`, `ReLU`, `SiLU` |
| `cutlass_fp8_per_tensor` | `CutlassFp8PerTensorConfig` | `FP8PerTensor×FP8PerTensor` | `SwiGLU`, `SwiGLUStep`, `GeGLU`, `GeGLUTanh`, `ReLU2`, `SiTU`, `PowLU`, `Identity`, `GELU`, `ReLU`, `SiLU` |
| `cutlass_humming` | `CutlassHummingConfig` | `MXFP4×FP8PerTensor` | `SwiGLU`, `SwiGLUStep`, `GeGLU`, `GeGLUTanh`, `ReLU2`, `SiTU`, `PowLU`, `Identity`, `GELU`, `ReLU`, `SiLU` |
| `cutlass_mxfp8` | `CutlassMxfp8Config` | `MXFP8×MXFP8` | `SwiGLU`, `SwiGLUStep`, `GeGLU`, `GeGLUTanh`, `ReLU2`, `SiTU`, `PowLU`, `Identity`, `GELU`, `ReLU`, `SiLU` |
| `cutlass_mxfp8_mxfp4` | `CutlassMxfp8Mxfp4Config` | `MXFP4×MXFP8` | `SwiGLU`, `SwiGLUStep`, `GeGLU`, `GeGLUTanh`, `ReLU2`, `SiTU`, `PowLU`, `Identity`, `GELU`, `ReLU`, `SiLU` |
| `cutlass_nvfp4` | `CutlassNvfp4Config` | `NVFP4×NVFP4` | `SwiGLU`, `SwiGLUStep`, `GeGLU`, `GeGLUTanh`, `ReLU2`, `SiTU`, `PowLU`, `Identity`, `GELU`, `ReLU`, `SiLU` |
| `cutlass_w4a16` | `CutlassW4A16Config` | `MXFP4×BF16` | `SwiGLU`, `SwiGLUStep`, `GeGLU`, `GeGLUTanh`, `ReLU2`, `SiTU`, `PowLU`, `Identity`, `GELU`, `ReLU`, `SiLU` |
| `cutlass_w4a8` | `CutlassW4A8Config` | `INT4×FP8PerTensor` | `SwiGLU`, `SwiGLUStep`, `GeGLU`, `GeGLUTanh`, `ReLU2`, `SiTU`, `PowLU`, `Identity`, `GELU`, `ReLU`, `SiLU` |
| `firefly_nvfp4` | `FireflyNvfp4Config` | `NVFP4×NVFP4` | `SwiGLU`, `SwiGLUStep`, `GeGLU`, `GeGLUTanh`, `SiTU`, `ReLU2` |
| `frost_low_latency` | `FrostLowLatencyConfig` | `BF16×BF16` | `SwiGLU`, `SiTU`, `GeGLU`, `GeGLUTanh`, `SwiGLUStep`, `PowLU`, `GELU`, `ReLU`, `ReLU2`, `SiLU`, `Identity` |
| `frost_low_latency` | `FrostLowLatencyConfig` | `DeepSeekFp8×DeepSeekFp8` | `SwiGLU`, `SiTU`, `GeGLU`, `GeGLUTanh`, `SwiGLUStep`, `PowLU`, `GELU`, `ReLU`, `ReLU2`, `SiLU`, `Identity` |
| `frost_low_latency` | `FrostLowLatencyConfig` | `FP16×FP16` | `SwiGLU`, `SiTU`, `GeGLU`, `GeGLUTanh`, `SwiGLUStep`, `PowLU`, `GELU`, `ReLU`, `ReLU2`, `SiLU`, `Identity` |
| `frost_low_latency` | `FrostLowLatencyConfig` | `FP8PerTensor×BF16` | `SwiGLU`, `SiTU`, `GeGLU`, `GeGLUTanh`, `SwiGLUStep`, `PowLU`, `GELU`, `ReLU`, `ReLU2`, `SiLU`, `Identity` |
| `frost_low_latency` | `FrostLowLatencyConfig` | `FP8PerTensor×FP16` | `SwiGLU`, `SiTU`, `GeGLU`, `GeGLUTanh`, `SwiGLUStep`, `PowLU`, `GELU`, `ReLU`, `ReLU2`, `SiLU`, `Identity` |
| `frost_low_latency` | `FrostLowLatencyConfig` | `FP8PerTensor×FP8PerTensor` | `SwiGLU`, `SiTU`, `GeGLU`, `GeGLUTanh`, `SwiGLUStep`, `PowLU`, `GELU`, `ReLU`, `ReLU2`, `SiLU`, `Identity` |
| `frost_low_latency` | `FrostLowLatencyConfig` | `MXFP4×BF16` | `SwiGLU`, `SiTU`, `GeGLU`, `GeGLUTanh`, `SwiGLUStep`, `PowLU`, `GELU`, `ReLU`, `ReLU2`, `SiLU`, `Identity` |
| `frost_low_latency` | `FrostLowLatencyConfig` | `MXFP4×FP16` | `SwiGLU`, `SiTU`, `GeGLU`, `GeGLUTanh`, `SwiGLUStep`, `PowLU`, `GELU`, `ReLU`, `ReLU2`, `SiLU`, `Identity` |
| `frost_low_latency` | `FrostLowLatencyConfig` | `MXFP4×MXFP8` | `SwiGLU`, `SiTU`, `GeGLU`, `GeGLUTanh`, `SwiGLUStep`, `PowLU`, `GELU`, `ReLU`, `ReLU2`, `SiLU`, `Identity` |
| `frost_low_latency` | `FrostLowLatencyConfig` | `MXFP8×MXFP8` | `SwiGLU`, `SiTU`, `GeGLU`, `GeGLUTanh`, `SwiGLUStep`, `PowLU`, `GELU`, `ReLU`, `ReLU2`, `SiLU`, `Identity` |
| `frost_low_latency` | `FrostLowLatencyConfig` | `MXINT4×BF16` | `SwiGLU`, `SiTU`, `GeGLU`, `GeGLUTanh`, `SwiGLUStep`, `PowLU`, `GELU`, `ReLU`, `ReLU2`, `SiLU`, `Identity` |
| `frost_low_latency` | `FrostLowLatencyConfig` | `MXINT4×FP16` | `SwiGLU`, `SiTU`, `GeGLU`, `GeGLUTanh`, `SwiGLUStep`, `PowLU`, `GELU`, `ReLU`, `ReLU2`, `SiLU`, `Identity` |
| `frost_low_latency` | `FrostLowLatencyConfig` | `NVFP4×BF16` | `SwiGLU`, `SiTU`, `GeGLU`, `GeGLUTanh`, `SwiGLUStep`, `PowLU`, `GELU`, `ReLU`, `ReLU2`, `SiLU`, `Identity` |
| `frost_low_latency` | `FrostLowLatencyConfig` | `NVFP4×FP16` | `SwiGLU`, `SiTU`, `GeGLU`, `GeGLUTanh`, `SwiGLUStep`, `PowLU`, `GELU`, `ReLU`, `ReLU2`, `SiLU`, `Identity` |
| `frost_low_latency` | `FrostLowLatencyConfig` | `NVFP4×NVFP4` | `SwiGLU`, `SiTU`, `GeGLU`, `GeGLUTanh`, `SwiGLUStep`, `PowLU`, `GELU`, `ReLU`, `ReLU2`, `SiLU`, `Identity` |
| `prims_ts` | `PrimsTsConfig` | `BF16×BF16` | `SwiGLU`, `ReLU2`, `SiLU` |
| `prims_ts` | `PrimsTsConfig` | `DeepSeekFp8×DeepSeekFp8` | `SwiGLU` |
| `prims_ts` | `PrimsTsConfig` | `FP8PerTensor×FP8PerTensor` | `SwiGLU`, `ReLU2`, `SiLU` |
| `prims_ts` | `PrimsTsConfig` | `MXFP4×BF16` | `SwiGLU` |
| `prims_ts` | `PrimsTsConfig` | `MXFP4×MXFP8` | `SwiGLU`, `GeGLU`, `SiTU`, `ReLU2`, `SiLU` |
| `prims_ts` | `PrimsTsConfig` | `MXFP8×MXFP8` | `SwiGLU`, `GeGLU`, `ReLU2`, `SiLU` |
| `prims_ts` | `PrimsTsConfig` | `NVFP4×NVFP4` | `SwiGLU`, `GeGLU`, `SiTU`, `ReLU2`, `SiLU` |
| `sm12x_fp8` | `SM12xFp8Config` | `DeepSeekFp8×DeepSeekFp8` | `SwiGLU` |
| `sm12x_mxfp8_mxfp4` | `SM12xMxfp8Mxfp4Config` | `MXFP4×MXFP8` | `SwiGLU`, `SiTU` |
| `sm12x_nvfp4` | `SM12xNvfp4Config` | `NVFP4×NVFP4` | `SwiGLU`, `SiTU`, `ReLU2` |
| `sm12x_nvfp4_bf16` | `SM12xNvfp4Bf16Config` | `NVFP4×BF16` | `SwiGLU`, `ReLU2` |
| `specialized_fp8_block` | `SpecializedFp8BlockConfig` | `DeepSeekFp8×DeepSeekFp8` | `SwiGLU` |
| `specialized_fp8_block_smallt` | `SpecializedFp8BlockSmallTConfig` | `DeepSeekFp8×DeepSeekFp8` | `SwiGLU` |
| `specialized_w4a16` | `SpecializedW4A16Config` | `NVFP4×BF16` | `ReLU2` |
| `trtllm_bf16_routed` | `TrtllmBf16Config` | `BF16×BF16` | `SwiGLU`, `SwiGLUStep`, `ReLU2` |
| `trtllm_fp4_routed` | `TrtllmFp4Config` | `MXFP4×BF16` | `SwiGLU` |
| `trtllm_fp4_routed` | `TrtllmFp4Config` | `MXFP4×MXFP8` | `SwiGLU`, `GeGLU`, `SiTU`, `ReLU2` |
| `trtllm_fp4_routed` | `TrtllmFp4Config` | `NVFP4×NVFP4` | `SwiGLU`, `SwiGLUStep`, `GeGLU`, `SiTU`, `ReLU2` |
| `trtllm_fp8_block` | `TrtllmFp8BlockConfig` | `DeepSeekFp8×DeepSeekFp8` | `SwiGLU` |
| `trtllm_fp8_block` | `TrtllmFp8BlockConfig` | `MXFP8×MXFP8` | `SwiGLU`, `SwiGLUStep`, `GeGLU`, `ReLU2` |
| `trtllm_fp8_per_tensor` | `TrtllmFp8PerTensorConfig` | `FP8PerTensor×FP8PerTensor` | `SwiGLU`, `SwiGLUStep`, `ReLU2` |
| `trtllm_mxint4_routed` | `TrtllmMxInt4Config` | `MXINT4×BF16` | `SwiGLU` |
| `w4a16_mxfp4_latent` | `W4A16MxFp4LatentConfig` | `MXFP4×BF16` | `SiTU` |
<!-- END GENERATED MOE ACTIVATION MATRIX -->

The batch-invariant fp4 backend (`BatchInvariantFp4Config`) computes the exponential and the divisions of the typed activations
above with the part's SFU (`ex2.approx` / `rcp.approx`) on its NVFP4 x NVFP4 and MXFP4 x MXFP4 pairs: deterministic and
batch-invariant per part, the bits a property of the architecture family (the fold's instruction class and the SFU tables;
SM100 and SM103 are one family, SM107 another), so an output is not, in general, equal across families; the ReLU family and
`PowLU` are the declared sequences with no SFU step. The tests pin the SFU tables' digest per part they run on; on a part
without a pinned digest the digest test skips and reports the part's digest, and the classes run unchanged (deterministic and
batch-invariant on that part). The verification standard is in `flashinfer/batch_invariant/README.md`.

The batch-invariant fp8-block backend (`BatchInvariantFp8BlockConfig`, the MXFP8×MXFP8 pair) and the fp4 backend's
MXFP4×MXFP8 pair are exact: their GEMM1 chain is the bf16 backend's declared sequence with every step correctly rounded,
the UE8M0 block scales are operands of the instruction and the intermediate's requantization is the batch-invariant MXFP8
quantizer's chain, so no SFU table enters the bits; the one architecture dimension of these classes is the instruction
class of the part (the SM107 step folds 64 elements, the SM100 / SM103 step 32; the SM100 / SM103 mixed step reads the
e2m1 weight in 128-element runs, so `H` and `I` are multiples of 128 there), carried by `fingerprint("fused_moe_mxfp8",
..., arch=)` / `fingerprint("fused_moe_mxfp4w8a", ..., arch=)`.

The fp8-block backend's DeepSeekFp8×DeepSeekFp8 pair (the block-scale classes `moe.e4m3bs.<act>` at 128-wide blocks and
`moe.e4m3bs32.<act>` at 32-wide ones) is exact as well: the fp32 block scales are multiplied into the promotion of the fp8
instruction's fold per block (`fma.rn(mul.rn(s_a, s_b), P_kb, acc)` in block order), GEMM1's chain is the bf16 backend's
declared sequence and the intermediate's requantization is the `fp8bs.quant` chain (the block amax, `fmax(amax / 448, 1e-12)`,
one correctly rounded reciprocal, the saturating conversion), so no SFU table enters the bits; the fp8 instruction folds the
same 32 elements on every part, so these classes have no architecture dimension (`fingerprint("fused_moe_fp8bs", ...)` takes
none). The pair's activation scales are the fp32 `[H / block, num_tokens]` tensor `prepare_activations` returns; the backend
tells that layout from a token-major `[num_tokens, H / block]` tensor by its shape and refuses the latter, so at
`num_tokens = H / block`, where the two shapes are one, a transposed tensor cannot be detected and is read as the pair's
layout: pass the scales as `prepare_activations` produced them.

For the explicit SM100/SM103/SM107 low-token `frost_low_latency` backend, see the
[usage, qualification and extension guide](../frost_low_latency_moe.md).

This table records activation classes, not every accepted scalar value. For
example, TRT-LLM FP8 per-tensor and b12x accept only default-scalar `SwiGLU`,
while other runner-specific restrictions remain in `check_support()`.

TRT-LLM FP4 SiTU is supported on SM100/SM103 but rejected on SM107 while the
pinned Rubin BMM artifact predates `SiTuGlu`.

CuTe-DSL SiTU with MXFP4×MXFP8 or MXFP8×MXFP8 requires
`CuteDslConfig(swap_ab=True)` on SM100/SM103.

CuTe-DSL SiTU uses its existing scalar ABI (`situ_beta` and
`situ_linear_beta`); its flat kernel does not expose a separate SiTU
`clamp_limit`, so that non-default field is rejected. CUTLASS SiTU uses the
same two native keys and likewise has no clamp channel or unclamped-linear
encoding, so `clamp_limit` and `linear_scale=None` are rejected there too.
`SiTU()` defaults to the canonical Kimi-K3 scales, which are the CUTLASS
`SituAdaptor` compile-time defaults, so CUTLASS materializes config-derived
per-expert tensors only for a non-default value. The TRT-LLM path cannot do the
same: it reuses the SwiGLU alpha/beta channels, whose null default is
`1.0`/`1.0` for SiTU, so its runners require the tensors even at the default.
b12x runners keep their flat-proven activation subsets. Weight preparation
derives GEMM1 rows from `activation.is_gated` across backends (`2I` gated, `I`
non-gated) and forwards the gated mode into TRTLLM row permutations.

### Specialized backend (`specialized`)

`SpecializedMoEConfig()` is the one backend for MoE kernels generated for a
single served configuration: a model's expert geometry, routing, quantization and
token counts on one GPU architecture (for example by a kernel-generation workflow
from serving logs). Such a kernel is a fused fast path for that configuration
only, so it does not get a backend of its own; it registers as a kernel of this
backend.

- **Registration.** Each kernel is a self-contained subpackage of
  `flashinfer/fused_moe/backends/specialized/kernels/` that exports `KERNEL`, a
  `SpecializedMoEKernel` subclass (`backends/specialized/kernel.py`) named after
  the subpackage. The subpackage holds the kernel's configuration guard, per-call
  guard, token-count allowlist (package data), lazy per-device build, launch and
  diagnostics; its CUDA or CuTe DSL sources stay in the usual places (`csrc/`,
  `flashinfer/jit/`, `flashinfer/fused_moe/cute_dsl/`).
  `backends/specialized/registry.py` finds the subpackages, so adding a kernel
  edits no shared file. `registered_kernels()` lists them, `stats()` returns
  their diagnostics, and kernels with AOT modules hand them to `flashinfer.aot`
  through the registry.
- **Selection.** `SpecializedMoEConfig.supported(arch)` is true when a registered
  kernel runs on that architecture. At `MoELayer` construction the runner
  (`SpecializedMoERunner`) binds every kernel whose declarations (quantization
  pair, output format, activation class, routing modes, expert parallelism,
  fused shared experts) and configuration guard admit the layer's configuration;
  with none bound, the layer skips the backend. The runner's class declarations
  are the union of the registered kernels', so the backend is left out of the
  generated activation matrix above, which lists backends whose capabilities are
  fixed in code.
- **Weights and numerics.** A kernel reads the weight view of the backend whose
  data path it computes (for example `trtllm_bf16_routed` or
  `trtllm_fp8_block`), so a default `MoELayer` needs no extra preparation, and it
  keeps that backend's roundings and fp32 accumulation. A kernel that owns its
  weight view is the exception (below).
- **Per call.** `accepts()` asks the bound kernels in name order and the first
  that admits the call runs it. A call no kernel admits (token count outside its
  allowlist, tensor layout, device) runs on the other candidates. A kernel's
  allowlist holds only the calls where it was measured faster than the other
  backends, so the backend is first in the default list and prefers itself
  (`prefer_when_accepted`): outside `flashinfer.autotune(True)`, `MoELayer`
  runs an admitted call on it without timing the other candidates; under
  `autotune(True)` it is timed against them like any candidate.
- **Build and CUDA graphs.** A kernel is built for a device by the first eager
  call it admits, never at import or construction. Under CUDA-graph capture a
  call of a kernel that reads another backend's view (a kernel that owns its
  view: see "Kernels that own their weight view" below) is admitted only when
  the kernel is built and the layer already admitted
  that token count eagerly, so its winner was selected outside capture; otherwise,
  including the first call of a token count under capture, the call is captured
  on another candidate, untimed. That needs another configured backend that
  accepts the call with its weight view prepared (in the default list, the backend
  whose view the kernel reads); with the specialized backend alone such a call
  raises `NotImplementedError`, so make an eager call of every token count before
  capturing it. `MoELayer.reset_winner()` forgets those admissions with
  the winners, and a winner-cache miss under capture leaves the backend out of
  the selection and caches it for the remaining candidates only, so a later eager
  call of that bucket still selects among all of them. Nothing is built or timed
  inside a capture.
- **Kill switch.** `FLASHINFER_SPECIALIZED_KERNEL_DISABLE=1`, read at call time,
  keeps every call on the other candidates (the runner rejects the call before
  asking any kernel). A selection stored outside `MoELayer.__call__`
  (`_prepare_tactic` / `_run_tactic`) is re-checked against `accepts()`
  (`stored_selection_requires_accepts`), so it falls back to an ordinary
  selection too.
- **Kernels that own their weight view.** A kernel whose pipelines need a
  weight layout no other backend prepares sets `owns_weight_view` (its
  `weight_view` is `"specialized"`). `SpecializedMoEConfig.prepare_weights`
  builds that view from the canonical BF16 weights
  (`SpecializedMoEKernel.prepare_view`, tagged with the kernel's name) for the
  first registered kernel of that kind that serves the layer
  (`view_rejection`; with the layer's `MoEConfig` also `config_rejection`), and
  the caller registers it under `"specialized"`. Keeping a second copy of the
  experts for a per-call fallback is not an option for such a kernel, so it
  serves whole layers and every decision is made once per layer, when the
  weights are prepared: the kill switch, the device and the weight geometry. A
  layer it does not serve (or any layer while the switch is set) gets
  `NotImplementedError` and is prepared for another backend instead (for
  MXFP4 x MXFP4, `BatchInvariantFp4Config`, which serves the full expert set
  only; a layer is built with both backends as candidates and holds exactly
  one of the two views). A layer holding the view admits every call
  that keeps the kernel's tensor contract, also after the switch is set and
  under capture. Holding no other backend's view, such a layer has the
  specialized runner as its only eligible candidate, so a winner-cache miss
  under capture selects it anyway (`capture_requires_eager_selection` leaves a
  runner out of a capture-time selection only while another eligible runner
  remains) and the call runs on the kernel if it is built. The kernel builds every token count up to
  `tune_max_num_tokens` on the layer's first eager call (or in
  `prepare_weights` when given the `MoEConfig`): it compiles one program set
  per token bucket (a maximal token range served by one pipeline with one
  compile key) and launches each once on a dummy problem, so no capture
  compiles; a call captured before either raises. The workspaces are
  shared by the layers of one geometry on a device, sized for the largest token
  count each pipeline serves, so the calls of those layers must run in stream
  order on one stream, as a model's layers do.
- **`mxfp4_w4a4_sm100`.** The registered kernel that owns its view: routed
  MXFP4 x MXFP4 MoE on SM100/SM103 with BF16 activations quantized in-kernel
  (the `mxfp4_quantize` rule), GEMM1, SwiGLU, the MXFP4 intermediate, GEMM2 and
  the fp32 routing-weighted sum.
  Its envelope (`envelope.json`): top-k 8; 128 to 384 experts, all local or an
  equal slice of at least 1/64 of them; hidden size 4096 to 7168 and intermediate
  size 256 to 2048, both multiples of 256; the default `SwiGLU()`; pre-routed
  calls, and router-logits calls with single-group DeepSeek-V3 routing; every
  token count up to the layer's `tune_max_num_tokens` (as for every backend,
  `MoELayer` rejects a larger call: raise the ceiling or split the call). The
  pipelines are built for at most 16384 tokens per launch (`max_tokens`; a
  smaller `tune_max_num_tokens` builds only up to it), so a call above 16384
  tokens, which a ceiling above 16384 admits, runs as full 16384-token row
  slices followed by the remainder (16385 tokens: 16384 and 1) on the same
  workspaces (views of the call's tensors, so nothing is allocated and the
  slices record into a CUDA graph like one call). The batch-invariant backend
  is the correctness and rollback path of the layers outside the envelope that
  it serves (the full expert set with `do_finalize=True`, which both backends
  require, and a routing bias with DeepSeek-V3 routing from router logits;
  functional, not accelerated: about 1.1x to 2.2x the kernel's time per call,
  which is also the cost of the kill switch; its router-logits path adds 7 to
  23 us at one token, so pre-routed packs are preferred). It refuses
  expert-parallel shards, so a shard the kernel declines (outside the envelope,
  or any shard under the kill switch) has no MXFP4 x MXFP4 backend on
  SM100/SM103: `SpecializedMoEConfig.prepare_weights` given the layer's
  `MoEConfig` raises `NoEligibleBackend` with the reason while the weights are
  loaded (`_expert_parallel_dead_end`: no other backend of the quantization on
  the device declares `supports_expert_parallelism`). That is the fail-fast
  check, so pass the `MoEConfig`: `MoELayer` construction raises it too, with
  both backends' reasons, only for a shard outside the envelope; the kill switch
  is read when the weights are prepared, not at construction, so under it a
  shard inside the envelope builds its `MoELayer` and would fail only at its
  first call (`NotImplementedError`: no backend holds a weight view). For the
  same reason the switch does not move a layer that already holds the kernel's
  view: rolling a loaded model back means setting it, preparing the weights
  again (the batch-invariant view), rebuilding the `MoELayer` and capturing its
  CUDA graphs again. Each call runs one of several CuTe DSL pipelines chosen
  from its token count, `T * top_k` and the geometry (compact decode, small
  batch, blocked prefill, and N-block-major GEMM2 variants), all reading one
  weight layout. The choice is a pure function of the token count and the
  geometry, set from per-call measurements on SM100 and SM103 against the
  trtllm-gen NVFP4 and MXFP4 x MXFP8 backends: GLM-5.3 at MoE TP1 to TP8, EP8
  to EP64 (every slice of EP16), TP x EP combinations and MTP token counts,
  each correct against the MXFP4 reference. No pipeline waits on a grid-wide barrier: the small-batch
  decode runs its BF16 finalize as its own launch, and overlapped stages
  (GEMM1 and GEMM2, GEMM2 and the finalize) are separate grids that wait only
  on counters published by the earlier grid, so a call completes while other
  streams hold SMs. With GLM-5.3 TP4 geometry and a ceiling of 8192 tokens the
  build compiles 20 buckets (about a minute) and the workspaces take about
  2.9 GB per device; with a ceiling of 16384 tokens or more (the launch
  ceiling), 21 buckets in 50-65 s and 3.9 GB (TP8 18 buckets / 3.8 GB, TP2
  4.5 GB, TP1 4.7 GB, EP8 / EP16 / EP64 2.3-2.4 GB), once per geometry and
  device, shared by all of its layers.

### Today's MVP Cut

This is the May 27, 2026 working slice (executed May 31, 2026). It should improve the current PR without expanding it beyond NVFP4, CuteDSL plus TRTLLM-Gen, pre-routed inputs, cross-backend autotune, CUDA graph tests, and benchmark evidence.

| Priority | Status | Task | Why it fits today |
| --- | --- | --- | --- |
| P0 | [x] | Keep local `moe_api`, `origin/moe_api`, and PR #3093 on the same head commit before editing. | Avoids iterating on a stale branch or accidentally reviewing a different PR state. |
| P1 | [x] | Align the CPU config tests with the actual MVP API surface. | Fast, no GPU required, and removes obvious API/test drift before deeper validation. |
| P1 | [x] | Wire `local_expert_offset` into TRTLLM routed top-k packing and add a focused pre-routed EP-offset test. | Small correctness fix inside MVP scope; prevents wrong packed expert IDs for nonzero local shard offsets. |
| P1 | [x] | Add fail-fast MVP validation for quant variant, activation assumptions, backend set, and pre-routed-only inputs. | Answers the config-support review concern without building a full backend discovery API today. |
| P2 | [x] | Decide and document the `MoELayer` reuse contract for this PR: one layer per tuned shape/bucket, or shape-aware winner cache. | Avoids a hidden behavioral trap while keeping implementation scope explicit. |
| P2 | [x] | Thread `tune_max_num_tokens` into runner tuning configs enough to make the current benchmark sweep honest. | Needed if the 16K-token row remains in the MVP evidence path. |
| P2 | [x] | Run the unified NVFP4 benchmark sweep on the intended GPU and record winner/per-candidate latency evidence. | Converts the branch from "implemented" to "PR argument is supported by measurements." |

> **Mid-cut discovery (blocker, resolved).** While validating on B200, both MVP runner adapters turned out to have *never* run against the post-`main`-merge `core.py`: `TrtllmFp4RoutedRunner` targeted a raw-`moe_op` API the module factory does not expose, and `CuteDslNvfp4Runner` read its `tuning_config` off the class and under-populated its input list. The runners are listed as "Landed" above, but the layer / autotune / CUDA-graph tests could not actually execute. Fixing this was a prerequisite for the P2 evidence items and is recorded in the Decision Log below; it stayed within MVP scope (no new backends, dtypes, or routing modes).

#### Decision Log — May 31, 2026 working slice

Decisions made while executing the cut above, recorded so reviewers see the *why*, not just the diff.

- **P0 — branch alignment verified.** Local `moe_api`, `origin/moe_api`, and PR #3093 head all resolve to the same commit (`1f74494b` at the time of writing), so the cut edits the live PR state. The most recent prior change on the branch (`fix(fused_moe): align TrtllmFp4RoutedRunner with hybrid token buckets`) is already reflected in `runners.py`.
- **P1 / CR1 — single-knob `QuantVariant`, explicit `BackendOptions(candidates=...)`.** The CPU config tests (`tests/moe/test_moe_api.py`) were rewritten to match the implementation rather than the other way around. Rationale: the implementation deliberately collapsed the older `QuantDtype` + `QuantGranularity` + `Fp8Variant` triple into one `QuantVariant` enum (`NVFP4`, `MxFp8`, `DeepSeekFp8`, `FP8PerTensor`, `MxInt4`, `MXFP4`, `BF16`). One knob is simpler for the MVP and still distinguishes the cases reviewers flagged (C14 MXFP4 block size, C28 activation+weight dtype) because each becomes a distinct enum member. The `|` pipe-operator sugar and a richer multi-field `QuantConfig` are listed as Explicit Non-Goals for this MVP, so the canonical spelling is the explicit `BackendOptions(candidates=(...))` already used by the GPU test (`tests/moe/test_unified_moe_api.py`) and the benchmark. Verified: 84 CPU tests pass in the B200 container. **Superseded (2026-09):** `QuantConfig` now carries `weight` / `activation` / `output` `QuantFormat` axes and `QuantVariant` has been removed; see "QuantConfig three-axis formats" below.
- **Runner rework (blocker fix) — delegate to the canonical inner runners.** `TrtllmFp4RoutedRunner` now wraps `core.MoERunner` (newly exported from `get_trtllm_moe_sm100_module()`), mirroring how `CuteDslRunner` wraps `CuteDslFusedMoERunner`. `pack_inputs` builds the `MoEInputs` list (with an allocated output buffer and the kernel-required `topk_weights` placeholder for `PackedPrecomputed`) plus a static weight/config kwargs dict; `forward`/`get_valid_tactics` delegate to the inner runner, which owns the one fragile raw-op launch. This keeps the unified adapters thin and resistant to future `core.py` signature drift. The CuteDSL adapter additionally appends the optional `moe_output` buffer (index 11) its tuning_config declares as dynamic. The nvfp4 activation scale is viewed to `float8_e4m3fn` (the canonical Pack may carry raw `uint8` bytes; trtllm-gen accepts the *linear* scale layout, so no per-call swizzle is needed). Validated on B200: all 9 `tests/moe/test_unified_moe_api.py` pass.
- **P1 / CR3 — offset read from config, not a dead parameter.** `pack_inputs` no longer takes a `local_expert_offset` argument (no caller ever passed it, so it silently defaulted to 0); it reads `ExpertConfig.local_expert_offset` off the runner's own config. A focused SM100 test (`TestTrtllmRoutedPackingContract`) decodes the packed ids for offsets 0/32/96 and asserts GLOBAL ids are packed, with `local_expert_offset` passed to the kernel separately.
- **P1 / CR6 — fail fast at construction.** `MoELayer._validate_mvp_scope` raises `NotImplementedError` for any non-`NVFP4` quant variant or non-`Swiglu` activation, and the "no usable backend" error now names the MVP-supported backend set. Pre-routed-only is structural (the layer consumes `MoEActivationPack`, which carries `selected_experts`/`final_scales`). Covered by CPU tests in `TestMoELayerMVPValidation`.
- **P2 / CR4 — bucket-keyed winner cache.** The cross-backend winner can legitimately differ across token-count buckets (the per-tactic autotuner is already bucket-aware), so `MoELayer` now caches `(runner, tactic)` keyed by `map_to_hybrid_bucket(num_tokens, tune_max_num_tokens)` instead of a single `_winner`. Reusing one layer across token counts re-selects correctly per bucket; `winner_backend` reports the most-recent call's choice and `reset_winner()` clears all buckets. This removes the silent stale-winner trap without forcing one-layer-per-shape on callers.
- **P2 / CR5 — token ceiling threaded for free.** Because the reworked TRTLLM runner builds its tuning config via `MoERunner._make_tuning_config(tune_max_num_tokens=ExecutionConfig.tune_max_num_tokens)`, the num_tokens buckets now honor the configured ceiling, so a 16384-token sweep tunes against 16384-token buckets rather than a hard-coded 8192.
- **CR2/CR7 — first-class NVFP4 weight prep.** Added `flashinfer/fused_moe/prepare.py` (`prepare_trtllm_fp4_weights`, `prepare_cute_dsl_nvfp4_weights`) and exposed them as `TrtllmFp4Config.prepare_weights` / `CuteDslConfig.prepare_weights` so callers do `weight_pack.prepare_for("trtllm_fp4_routed", TrtllmFp4Config.prepare_weights(w1, w2, ...))` (the workflow reviewer C7 described). Deleted the byte-identical `_build_trtllm_view` / `_build_trtllm_nvfp4_view` copies from the test and benchmark; the benchmark now builds *both* backend views from the same bf16 weights via the helpers. The `prepare_weights` staticmethods lazily import the heavy prep so `api.py` stays pure-data. Validated: test suite 9/9 (TRTLLM view), benchmark runs both candidates (CuteDSL view). Activation-scale prep remains a smaller follow-up.
- **P2 — benchmark evidence (B200, SM100).** `benchmarks/flashinfer_benchmark.py --routine unified_nvfp4_moe` referenced an undefined `_create_cute_dsl_moe_test_data`; pointed it at the canonical `create_moe_tensors` (the same helper the GPU test uses). Sweep at `hidden=1024, intermediate=512, num_experts=32, top_k=2`, NVFP4 + Swiglu, CUDA-graph timing (CUPTI unavailable → CUDA events). One row per candidate; `*` marks the cross-backend winner. The 16384-token row exercises the CR5 ceiling.

  | num_tokens | winner | cute_dsl_nvfp4 (ms / TFLOP·s⁻¹) | trtllm_fp4_routed (ms / TFLOP·s⁻¹) |
  | --- | --- | --- | --- |
  | 128   | cute_dsl_nvfp4 | 0.016 / 49.5   | 0.017 / 48.3  |
  | 512   | cute_dsl_nvfp4 | 0.018 / 182.1  | 0.020 / 163.2 |
  | 2048  | cute_dsl_nvfp4 | 0.023 / 554.8  | 0.033 / 392.2 |
  | 8192  | cute_dsl_nvfp4 | 0.040 / 1274.9 | 0.067 / 766.3 |
  | 16384 | cute_dsl_nvfp4 | 0.067 / 1546.8 | 0.108 / 954.3 |

  CuteDSL wins across the swept range for this geometry; the cross-backend selection, per-candidate latency, and winner introspection (`winner_backend`) all flow through to CSV/stdout as the benchmark intends (CR10/CR11).
- **CR10/CR11 — `--refcheck` for the unified routine.** Because both backend views now derive from the same bf16 weights, the benchmark can verify each candidate against one `compute_reference_moe_fp4` bf16 reference. With `--refcheck`, each row prints `[REFCHECK] unified/<backend>: PASS/FAIL`; a failure errors unless `--allow_output_mismatch`. Validated on B200: both `cute_dsl_nvfp4` and `trtllm_fp4_routed` report 100% within tolerance (atol≈0.13).

#### Cross-backend autotune value + a selection bug (DeepSeek-V3, B200)

The whole point of `MoELayer` is to pick the faster backend *per shape*. A DeepSeek-V3 sweep (hidden=7168, intermediate=2048, num_experts=256, top_k=8, NVFP4+Swiglu; EP=1) makes the case — and surfaced a real selection bug.

All numbers below were **regenerated end-to-end (2026-06-01, B200) via `benchmarks/flashinfer_benchmark.py --routine unified_nvfp4_moe`** — the perf-tracking driver, not a side harness. One invocation per shape emits both per-candidate `[PERF]` rows *and* the `MoELayer` winner, so a single sweep yields all three comparisons (`benchmarks/bench_unified_moe.sh` drives it). The per-candidate latency *is* that backend's within-backend-autotuned time.

| num_tokens (EP=1) | cute_dsl_nvfp4 (ms) | trtllm_fp4_routed (ms) | MoELayer winner | regime |
| --- | --- | --- | --- | --- |
| 1     | 0.046 | **0.042** | cute_dsl_nvfp4 † | noise tie |
| 16    | 0.428 | **0.365** | trtllm_fp4_routed | low-latency |
| 64    | 0.938 | **0.822** | trtllm_fp4_routed | low-latency |
| 128   | 1.072 | **0.901** | trtllm_fp4_routed | low-latency |
| 256   | 1.115 | **0.936** | trtllm_fp4_routed | low-latency |
| 512   | 1.134 | **0.942** | trtllm_fp4_routed | low-latency |
| 1024  | **1.199** | 1.306 | cute_dsl_nvfp4 | throughput |
| 2048  | **1.226** | 1.311 | cute_dsl_nvfp4 | throughput |
| 4096  | **1.624** | 1.711 | cute_dsl_nvfp4 | throughput |
| 16384 | **3.742** | 4.613 | cute_dsl_nvfp4 | throughput |

The winner **flips with a sharp crossover between 512 and 1024 tokens**: TRTLLM-gen wins the entire low-latency regime (16–512 tokens, ~15–17% faster) — consistent with its known small-batch specialization (cf. PR #2529) — while CuteDSL wins large-batch throughput (≥1024, up to ~19% faster at 16384). Neither single-backend strategy dominates, so cross-backend autotune is ≥ either backend alone and strictly faster wherever the other clearly loses. Both backends pass `--refcheck` at this geometry (t=1024: 100% within tol vs the bf16 reference), so the comparison is between two numerically-correct implementations — not one that is fast because it is wrong.

† **t=1 is a noise tie.** At ~40-µs kernels the two backends are within ~4 µs (~9%); the selector's internal timing picked CuteDSL on this run while the benchmark's independent per-candidate re-timing shows TRTLLM marginally faster, and the pick flips run-to-run (an earlier cross-check picked TRTLLM at t=1). The ~4 µs cost of the "wrong" choice at the smallest shape is negligible. This is the measurement noise floor, distinct from the systematic bug below.

**Selection bug found & fixed.** An earlier sweep mis-picked the *slower* backend even at well-separated shapes (e.g. EP1 t=1024 picked TRTLLM though CuteDSL was clearly faster). Cause: `MoELayer._select_winner` timed candidates with a no-CUDA-graph 10-iter `bench_gpu_time`, so at low token counts launch/Python overhead dominated the median. Fix: time the selection with CUDA graph + 30 iters (matching deployment and the benchmark's own per-candidate timing). After the fix the winner tracks the faster backend at every well-separated shape; only genuine near-ties (t=1, and t≈4096 where the gap is a few %) remain coin-flips, as expected. (Requires a warmed-up layer — the autotune pass — not a cold graph capture.)

**The optimal backend depends on geometry *and* batch — which is the whole motivation.** The small-geometry sweep above (hidden=1024, intermediate=512, 32 experts) has CuteDSL winning at *every* token count, whereas the DeepSeek-V3 geometry (hidden=7168, 256 experts) hands the entire ≤512-token regime to TRTLLM-gen. So there is no fixed "use backend X" rule even per-batch-size — the right choice moves with the full problem shape. A per-shape cross-backend selector is therefore the only way to stay on the frontier without hand-tuning a routing table, which is exactly what `MoELayer` automates.

**Wide-EP: local-only MVP proxy (realistic EP deferred).** The first EP=16 sweep was unfaithful — it fed *global* routing ids (range 256) against only 16 local experts at `offset=0`, so the kernel skipped most tokens (implausibly low time) and the metrics over-counted weight bytes (impossible >50 TB/s). Fixed for the MVP by routing the activation *within* the local experts (`selected ∈ [0, local_num_experts)`), modeling a single rank as a complete MoE over its local experts. Every token is now computed locally, so latencies are real and the derived metrics are correct. Validated (DeepSeek-V3, local=16):

| EP16 tokens | CuteDSL (ms) | TRTLLM-gen (ms) | winner | bandwidth |
| --- | --- | --- | --- | --- |
| 1    | 0.045 | 0.045 | ~tie | ~4.4 TB/s |
| 16   | 0.077 | **0.073** | trtllm_fp4_routed | ~5.5 TB/s |
| 4096 | **0.696** | 0.975 | cute_dsl_nvfp4 | ~0.68 TB/s |

Bandwidth is now physically sane (≤6 TB/s) and both backends pass `--refcheck` at every shape. **Realistic wide-EP** — global top-k-of-N routing with cross-rank dispatch and the resulting per-rank load imbalance — is **out of scope for this PR** and tracked for the separate follow-on `moe_ep` API PR (see Post-MVP Carryover). The building blocks already exist: `compute_reference_moe_fp4` accepts `num_local_experts`/`local_expert_offset` and skips non-local tokens, and `bench_moe_deepseek.py` scales work by `local_fraction = num_local_experts/num_experts` (uniform-distribution assumption); a faithful version would feed each rank only its dispatched tokens rather than assume uniformity.

#### Legacy-vs-unified kernel equivalence (cross-check, 2026-06-01)

Diligence requested in review: confirm the unified benchmark measures the *same*
underlying trtllm-gen kernel as the legacy flat routine — not a different or
no-op path. Both go through `get_trtllm_moe_sm100_module()`; the legacy
`trtllm_fp4_block_scale_moe` is fed routing logits (routing runs *inside* the
kernel), whereas the unified `trtllm_fp4_routed` uses
`RoutingInputMode.PackedPrecomputed` (pre-routed → GEMM/activation/finalize
only). Same DeepSeek-V3 geometry (hidden=7168, intermediate=2048, 256 experts,
top_k=8, n_group=8, topk_group=4, routed_scaling_factor=2.5), B200, CUDA-graph
timing.

| num_tokens | legacy `trtllm_fp4_block_scale_moe` | unified `trtllm_fp4_routed` | Δ (unified − legacy) | unified `cute_dsl_nvfp4` | MoELayer winner |
| --- | --- | --- | --- | --- | --- |
| 1    | 0.047 ms | 0.041 ms | −13% | 0.045 ms | trtllm_fp4_routed |
| 1024 | 1.412 ms | 1.300 ms | −8%  | 1.199 ms | cute_dsl_nvfp4 |

The unified routed path tracks the legacy kernel to within ~8–13% and is
consistently *slightly faster* — by ~the in-kernel routing cost it legitimately
skips (≈6 µs at t=1, ≈0.11 ms at t=1024). That is the expected signature of "same
GEMM kernel minus routing," not a discrepancy; a no-op/half-pipeline would show a
5–10× gap. The per-shape winner flip (trtllm at t=1, CuteDSL at t=1024)
independently reproduces the DeepSeek crossover above. **Conclusion:** the
`unified_nvfp4_moe` benchmark measures the real kernel — functionality confirmed.

Repro: `benchmarks/flashinfer_benchmark.py --routine {trtllm_fp4_block_scale_moe, unified_nvfp4_moe}` at the geometry above (the legacy routine adds `--use_routing_bias --routing_method deepseek_v3 --use_shuffled_weight`).

### Remaining MVP Follow-Ups

| Status | Task | Review refs |
| --- | --- | --- |
| [x] | Align the MVP config API and config tests: `tests/moe/test_moe_api.py` was rewritten to `QuantVariant` plus explicit `BackendOptions(candidates=...)`; the `QuantDtype`/`Fp8Variant`/pipe-operator spelling was dropped (see Decision Log). | CR1 |
| [x] | NVFP4 **weight** prep is now first-class: `flashinfer/fused_moe/prepare.py` provides `prepare_trtllm_fp4_weights` / `prepare_cute_dsl_nvfp4_weights`, exposed as `TrtllmFp4Config.prepare_weights` / `CuteDslConfig.prepare_weights` (per C7). The duplicated `_build_trtllm_view` (test) and `_build_trtllm_nvfp4_view` (benchmark) are removed; both call sites use the helper. **Activation** prep is the remaining slice: the Pack carries one `hidden_states_scale`, and trtllm-gen happily consumes the linear-layout scale (the runner only re-`view`s `uint8`→`float8_e4m3fn`), so a first-class activation-prep helper (and a future swizzled-activation backend) is the leftover follow-up. | CR2, CR7 |
| [x] | Wire `ExpertConfig.local_expert_offset` into TRTLLM `pack_inputs(...)` (read from config) and add an EP-offset test (`TestTrtllmRoutedPackingContract`) for the pre-routed path. | CR3 |
| [x] | Layer reuse contract decided: bucket-keyed winner cache (`map_to_hybrid_bucket`), so reuse across token counts re-selects per bucket. See Decision Log. | CR4 |
| [x] | `ExecutionConfig.tune_max_num_tokens` is threaded into the TRTLLM runner tuning config via `MoERunner._make_tuning_config`; benchmark-sweep validation is the remaining P2 evidence item. | CR5 |
| [x] | Added `MoELayer._validate_mvp_scope` (NVFP4 + Swiglu fail-fast) and a clearer no-usable-backend error; pre-routed-only is structural via `MoEActivationPack`. Covered by `TestMoELayerMVPValidation`. | CR6, C37-C38 |
| [x] | Documented the as-built MVP in the new "MVP As-Built Reference" subsection: end-to-end example plus `MoEActivationPack` / `MoEWeightPack`, first-class `prepare_weights`, two-stage cross-backend autotune, per-bucket winner caching, and `winner_backend` / `reset_winner` introspection. | CR7-CR9 |
| [x] | `unified_nvfp4_moe` runs end-to-end and emits `winner_backend` + per-candidate latency (one row per candidate; see the Decision Log evidence table) and now supports `--refcheck`: each candidate is verified against a shared bf16 reference (both views derive from the same bf16 weights). Validated on B200 — both backends 100% within tolerance. | CR10-CR11 |

### PR #3093 Review Threads — Reviewer Pass 2 (2026-06-02/03)

> **Status (2026-06-09): all resolved.** The second human-reviewer pass (G1–G7;
> `G1–G6` Reviewer 12 on `flashinfer/fused_moe/api.py`, `G7` Reviewer 13) is fully
> addressed and pushed — the bot threads (CodeRabbit ×6, Gemini ×3) and earlier
> self-notes were resolved in the 2026-06-01 pass. The per-thread decisions and
> rationale live in the commits (`fix(moe): … review comments` updates 1–3) and,
> for the structural threads, in the code + sections above: G1 enum
> consolidation (the enum block in `api.py` / `tllm_enums.py`), G4/G5 the
> `MoETensors` cluster drop ("Two packs, two lifetimes" + the pack rationale in
> `api.py`). The Reviewer 14 `_select_winner` thread remains tracked under Post-MVP
> Carryover (a deferred design decision, not part of this pass). The *open* MoE
> work includes the remaining fuzzer-filed global-scale gap, gh #3548,
> described under "Test Harness" above. The earlier gh #3547 EP-offset bug is
> fixed and retained as regression coverage.


### Test Harness — Forward-Compatible Fuzzer (PR #6, merged 2026-06-09)

`tests/moe/test_unified_moe_fuzz.py` (merged from `aleozlx/flashinfer#6`,
branch `yanxu/unified-moe-api-fuzzer`) drives the **real user-facing surface** —
one `MoEConfig` → `XxxConfig.prepare_weights(w1_bf16, w2_bf16, …)` →
`MoELayer`'s per-backend runners — so the production dispatch + the `prepare.py`
scale/layout plumbing are what's under test, where low-precision-MoE bugs
cluster.

**Forward-compatible by construction:**
- Backends are **auto-discovered from the live runner registry** (`layer.runners`);
  an unwired backend is skipped and gets covered the moment its runner lands —
  zero new test code.
- Weight prep is the uniform `cfg.prepare_weights(...)` (canonical bf16 in,
  quantize+layout internal).
- Per-dtype specifics live in one `_DTYPE` table (golden-input snap / activation
  pack / canonical reference / poison / tolerances). New dtype = one
  `DTypeHandler`; new backend = free.

**Verification model** (uniform per config): (1) no crash / no NaN-Inf where the
reference is finite; (2) numeric agreement vs a **single authoritative
quant-aware reference** — inputs snapped to the exact nvfp4 grid + sparsified so
a structural bug (dropped expert / wrong index / wrong scale role) is a gross
error, tolerance at the fp4 requant floor (~0.08); (3) per-backend determinism
(bitwise reproduce unless declared non-deterministic, e.g. CuteDSL atomic
finalize); (4) output-buffer poison (garbage+NaN/Inf in the kernel's `new_empty`
output → the torch→JAX buffer-hygiene guard); (5) autotune-tactic sweep (every
valid tactic matches, not just the default); (6) autotune-ON real path
(`autotune(True)` profiles+selects+caches a winner, output still matches); (7)
device-state probe (turns a context-corrupting IMA into a clean failure). A
sibling `test_autotune_cache_coherence` scenario covers the cross-call winner
cache (token-count sequence across bucket boundaries 4095/4096/4097).
Cross-backend agreement is **intentionally not** a check — an authoritative
tight reference already catches (and names) a deviating backend.

**Config space:** random non-pow2 (aligned) hidden/intermediate, odd/tile-boundary
token counts, routing-load skew, and ~30% **expert-parallel shards** (global >
local + `local_expert_offset` — the real deployment shape, in scope for the
single-GPU harness; the EP *collective* is not), all under a weight-memory
budget so one config never hogs the GPU.

**Known-failure ledger** (shared `tests/infra/test_helpers/fuzz_ledger.py`):
wrong-answer findings still run and report `xfail` after healthy backends;
crash-class findings are quarantined before launch. Unexpected passes fail
strictly so stale waivers are removed.

**CI gate (default-on).** The accumulated fuzzer runs by default and uses a
`shard_group` marker to keep all configurations in one pytest process.
`FLASHINFER_UMOE_FUZZ=0` remains an emergency waiver.

**Bugs this fuzzer found + filed** (the EP/scale regimes the prior suite never
exercised end-to-end):
- **gh #3547 (fixed)** — `trtllm_fp4_routed` returned all-zeros for EP shards
  (`local_expert_offset > 0`) because the offset was applied twice
  (pre-subtracted in `pack_inputs` and forwarded to the kernel). The fix passes
  global IDs and lets the kernel localize once. Its ledger entry has been
  removed; the EP-offset cases remain as regression coverage.
- **gh #3548** — activation **global-scale** gap: `prepare_*_weights` hardcodes
  `gs=1.0`/`fc2_input_scale=1.0`/`alpha=ones` and `MoEActivationPack` has no
  global-scale field, so calibrated-checkpoint scales are silently dropped
  (~2400× output inflation). This is roadmap item #5 below (a standardized
  intermediate-scale **QuantSpec** policy), not a quick fix; quick mitigation is
  to make `prepare_*` fail **loud** on a non-default scale. Partially resolved
  for per-tensor FP8: `trtllm_fp8_per_tensor` and `cutlass_fp8_per_tensor`
  take the calibrated `hidden_states_scale_global` / `intermediate_scale_global`
  as `prepare_weights` inputs (see "First-class prep" above).

**Roadmap (ranked, from the 2026-06-09 audit of 51 past MoE issues):** (1) a
Blackwell/SM120 **PR-CI runner** — highest leverage, since PR-gating CI tops out
at SM90 and the dominant fp4/MoE bug class is collected-then-skipped at PR time;
(2) N-run stress + per-test timeout under `--forked`; (3) curated production
shapes (DeepSeek-V3 / Llama-4 / Qwen3 / Mixtral + tile-window enumeration); (4) a
build-manifest oracle (assert each advertised backend×quant×arch instantiates a
kernel); (5) tighten the quantized-numeric net via the QuantSpec scale policy
(also unblocks #3548 and an independent fp32 reference).

### Post-MVP Carryover

| Status | Task | Review refs |
| --- | --- | --- |
| [ ] | Design a backend discovery/support-query API that can tell users whether a config is supported without trial-and-error execution. | C16, C18-C19, C37-C38 |
| [ ] | Decide the long-term custom routing extension point, including how routed MoE, caller-provided top-k IDs, and custom scoring functions should compose with fused backends. | C24-C27, C40-C41 |
| [ ] | Keep new routing enums aligned with the shared enum home instead of creating a parallel enum surface in the MoE API. | C42 |
| [ ] | Decide whether repro logs remain same-version-only or need a versioned schema for cross-version bug reports. | C4-C5, C39 |
| [ ] | **Realistic wide-EP** lands in the separate `moe_ep` API (PR #3453): global top-k-of-N routing + cross-rank dispatch/combine + per-rank load imbalance. This MVP only ships a *local-only* per-rank proxy (route within local experts). Coordination seam: `moe_ep`'s `MoEEpLayer.forward` does `dispatch → inner_compute → combine`, and `inner_compute` (identity today) is where this unified `fused_moe` path becomes the per-rank expert compute — so our `ExpertConfig.local_expert_offset` wiring and local-only benchmark proxy already model that compute side. Building blocks for faithful EP: `compute_reference_moe_fp4`'s `num_local_experts`/`local_expert_offset` local-skip, `bench_moe_deepseek.py`'s `local_fraction` metric scaling. (Detailed coordination review in `var/log/`.) | #3453 |
| [ ] | **Make the low-level trtllm-gen TVM-FFI ops take structured config objects instead of long positional argument lists** (§5). The mid-cut blocker (the unified runner rotting after a `main` merge silently inserted `routing_input_mode` / `topk_weights` / `per_token_scale` and moved the tactic arg) was a *positional-argument-drift* failure with no compile-time signal. Delegating to `core.MoERunner` reduced the fragile call to one site; a structured `…Node::FromObject(config)` boundary (C++ reads named struct members) would remove the failure mode entirely and let adapters pass dataclass configs through unchanged. Out of MVP scope — sequence it after the NVFP4 MVP lands. | §5 |
| [ ] | **Gate `MoELayer._select_winner` behind the tuner's tuning mode.** Today a bucket-miss unconditionally runs the cross-backend `bench_gpu_time` shootout — even outside `autotune(True)` and even for ops `AutoTuner` would treat as `skip_ops` (where `choose_one` is a pure cache lookup / immediate fallback). The MVP is always exercised under `autotune(True)`, so this is correct for the shipped tests/benchmark, but a production layer built without an autotune context still silently benchmarks on first use per bucket. Follow-up: gate the shootout behind `self.tuner.is_tuning_mode`; when false and the bucket is uncached, select via a deterministic priority order (the §4 `DEFAULT_PRIORITY` heuristic) instead of benchmarking, and honor `skip_ops`. Needs a decision on the priority order, so deferred rather than rushed. | review (Reviewer 14) |

### QuantConfig three-axis formats (2026-09)

`QuantConfig` now has three `QuantFormat` axes: `weight`, `activation`, and
`output`. `QuantConfig` itself is structural only (members must be
`QuantFormat`; no `torch.dtype` coercion). Legal combinations are runner
capabilities: `supported_quant_variants` plus `supported_output_formats`.
`QuantVariant` has been removed; spell every scheme as an explicit pair. W4A16
is `weight=QuantFormat.MXFP4` (TRTLLM / CUTLASS SM90) or
`weight=QuantFormat.NVFP4` (CuTe-DSL / b12x) with `activation=QuantFormat.BF16`.
An omitted axis is BF16 (unquantized): `QuantConfig()` is BF16×BF16 and
`QuantConfig(weight=QuantFormat.MXFP4)` is MXFP4×BF16; MXFP4×MXFP8 needs both
axes. Axes describe the MMA numeric format, not the dtype of the tensor that
crosses the Python API.
`output` defaults to BF16 and every current runner declares
`supported_output_formats == (BF16,)`, so the activation matrix is keyed by the
`weight×activation` pair only.

### Explicit Non-Goals For This MVP

| Status | Task | Notes |
| --- | --- | --- |
| [ ] | Keep FP8, MXFP4, and additional backend families out of this PR. | Track as follow-up runners after the NVFP4 path is solid. |
| [ ] | Keep general routing unification out of this PR. | This MVP assumes pre-routed inputs through `MoEActivationPack`. |
| [ ] | Keep broader public API ergonomics separate from MVP correctness. | Backend discovery, pipe-operator sugar, repro replay, and a full eager functional API can evolve after the MVP contract is stable. |


### Frost grouped DeepSeek block-FP8 candidates

The existing `DeepSeekFp8` preparation and activation packs also serve the SM90
and SM120 grouped Tensor Core paths. The bounded candidate region is finalized
H2048/I512/top-k10, default SwiGLU T4/T8 and default ReLU2/SiLU T8. BF16 entry
and prequantized E4M3 entry retain the same dynamic block-scale contract.
All sixteen FMA choices remain available; other shapes and custom parameters
retain FMA. No new public configuration or cross-backend auto-dispatch rule is
introduced. See [the Frost guide](../frost_low_latency_moe.md#grouped-deepseek-block-fp8-on-sm90-and-sm120)
for numerical boundaries and a full routed-expert GPU-time reproducer.
